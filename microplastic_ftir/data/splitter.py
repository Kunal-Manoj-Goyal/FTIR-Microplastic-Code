#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data Splitter for Microplastic FTIR Classification
====================================================

Creates train / validation / test splits using three strategies:

1. **Stratified Split** (baseline): random split stratified by polymer class.
   Used for within-dataset evaluation and literature comparison.

2. **Leave-One-Dataset-Out (LODO)**: iteratively holds out one entire
   *source* dataset as the test set, training on all others. This isolates
   instrument- and lab-specific bias (Hypothesis H1).

3. **Pristine-to-Weathered Domain Shift**: trains on pristine-only data
   and tests on weathered data. Quantifies the environmental degradation
   performance gap (Hypothesis H3). Also generates few-shot subsets for
   the domain adaptation recovery curve (Hypothesis H4).

All splitters return ``SplitResult`` objects that carry X, y arrays and
full metadata for downstream evaluation.

Usage:
------
    >>> from microplastic_ftir.data.splitter import DataSplitter
    >>>
    >>> splitter = DataSplitter(config)
    >>>
    >>> # Strategy 1: stratified
    >>> stratified = splitter.stratified_split(master_df, wavenumbers)
    >>>
    >>> # Strategy 2: LODO
    >>> lodo_folds = splitter.lodo_split(master_df, wavenumbers)
    >>>
    >>> # Strategy 3: domain shift
    >>> domain = splitter.domain_shift_split(master_df, wavenumbers)
"""

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold

from microplastic_ftir.utils.logging_utils import (
    get_logger,
    log_class_distribution,
    log_stage_header,
    LogTimer,
)

logger = get_logger(__name__)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class SplitArrays:
    """
    Holds the X, y arrays and metadata for one partition of the data.

    Attributes
    ----------
    X : np.ndarray
        Spectral matrix, shape (n_samples, n_features).
    y : np.ndarray
        Integer-encoded labels, shape (n_samples,).
    labels : np.ndarray
        String labels, shape (n_samples,).
    sample_ids : np.ndarray
        Sample identifiers.
    sources : np.ndarray
        Dataset source names.
    weathering : np.ndarray
        Weathering status per sample.
    """
    X: np.ndarray
    y: np.ndarray
    labels: np.ndarray
    sample_ids: np.ndarray
    sources: np.ndarray
    weathering: np.ndarray


@dataclass
class SplitResult:
    """
    Complete result of a data split operation.

    Attributes
    ----------
    train : SplitArrays
        Training partition.
    val : SplitArrays or None
        Validation partition.
    test : SplitArrays
        Test partition.
    label_encoder : dict
        Mapping of string labels → integer codes.
    label_decoder : dict
        Mapping of integer codes → string labels.
    wavenumbers : np.ndarray
        Wavenumber grid.
    split_name : str
        Human-readable name for this split.
    metadata : dict
        Additional metadata (e.g., held-out dataset name for LODO).
    """
    train: SplitArrays
    val: Optional[SplitArrays]
    test: SplitArrays
    label_encoder: Dict[str, int]
    label_decoder: Dict[int, str]
    wavenumbers: np.ndarray
    split_name: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_classes(self) -> int:
        """Number of classes."""
        return len(self.label_encoder)

    @property
    def class_names(self) -> List[str]:
        """Sorted list of class names."""
        return [self.label_decoder[i] for i in sorted(self.label_decoder.keys())]


@dataclass
class LODOResult:
    """
    Result container for all LODO folds.

    Attributes
    ----------
    folds : list of SplitResult
        One per held-out dataset.
    held_out_names : list of str
        Name of the held-out dataset for each fold.
    """
    folds: List[SplitResult]
    held_out_names: List[str]

    def __len__(self):
        return len(self.folds)

    def __iter__(self):
        return iter(zip(self.held_out_names, self.folds))


@dataclass
class DomainShiftResult:
    """
    Result container for the pristine → weathered domain shift.

    Attributes
    ----------
    base_split : SplitResult
        Train on pristine, test on weathered (zero-shot).
    few_shot_splits : dict
        {ratio: SplitResult} where a fraction of weathered data is
        added to training.
    pristine_only_split : SplitResult
        Pristine train/test (within-domain baseline).
    """
    base_split: SplitResult
    few_shot_splits: Dict[float, SplitResult]
    pristine_only_split: Optional[SplitResult] = None


# =============================================================================
# DATA SPLITTER
# =============================================================================

class DataSplitter:
    """
    Creates data splits for all three evaluation strategies.

    Parameters
    ----------
    config : Config
        Project configuration.
    """

    def __init__(self, config: 'Config'):
        self.config = config
        self.random_state = config.experiment.random_state
        self.train_ratio = config.experiment.train_ratio
        self.val_ratio = config.experiment.val_ratio
        self.test_ratio = config.experiment.test_ratio
        self.few_shot_ratios = config.experiment.few_shot_ratios

    # =========================================================================
    # COMMON HELPERS
    # =========================================================================

    def _encode_labels(
        self,
        labels: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, int], Dict[int, str]]:
        """Encode string labels to integers."""
        unique_labels = sorted(np.unique(labels))
        encoder = {label: idx for idx, label in enumerate(unique_labels)}
        decoder = {idx: label for label, idx in encoder.items()}
        encoded = np.array([encoder[l] for l in labels])
        return encoded, encoder, decoder

    def _extract_arrays(
        self,
        df: pd.DataFrame,
        spectral_cols: List[str],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract X, labels, sample_ids, sources, weathering from DataFrame.

        Returns
        -------
        tuple
            (X, labels, sample_ids, sources, weathering)
        """
        X = df[spectral_cols].values.astype(np.float64)
        labels = df['polymer'].values.astype(str)
        sample_ids = df['sample_id'].values.astype(str)
        sources = df['source'].values.astype(str)
        weathering = df['weathering'].values.astype(str)

        return X, labels, sample_ids, sources, weathering

    def _make_split_arrays(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        sample_ids: np.ndarray,
        sources: np.ndarray,
        weathering: np.ndarray,
        encoder: Dict[str, int],
    ) -> SplitArrays:
        """Build a SplitArrays object."""
        y = np.array([encoder[l] for l in labels])
        return SplitArrays(
            X=X, y=y, labels=labels,
            sample_ids=sample_ids,
            sources=sources,
            weathering=weathering,
        )

    def _get_spectral_cols(self, df: pd.DataFrame) -> List[str]:
        """Get spectral column names."""
        return [c for c in df.columns if c.startswith('wn_')]

    def _log_split_info(
        self,
        split_name: str,
        train_labels: np.ndarray,
        val_labels: Optional[np.ndarray],
        test_labels: np.ndarray,
    ):
        """Log information about a split."""
        logger.info("Split: %s", split_name)
        logger.info("  Train: %d samples", len(train_labels))
        if val_labels is not None:
            logger.info("  Val:   %d samples", len(val_labels))
        logger.info("  Test:  %d samples", len(test_labels))

    # =========================================================================
    # STRATEGY 1: STRATIFIED SPLIT
    # =========================================================================

    def stratified_split(
        self,
        df: pd.DataFrame,
        wavenumbers: np.ndarray,
    ) -> SplitResult:
        """
        Standard stratified train / val / test split.

        Parameters
        ----------
        df : pd.DataFrame
            Master DataFrame from DataHarmonizer.
        wavenumbers : np.ndarray
            Wavenumber grid.

        Returns
        -------
        SplitResult
            Split with train, val, and test partitions.
        """
        log_stage_header(logger, 'stratified_split', 'Standard stratified split')

        spectral_cols = self._get_spectral_cols(df)
        X, labels, sample_ids, sources, weathering = self._extract_arrays(
            df, spectral_cols
        )

        # Encode labels
        y, encoder, decoder = self._encode_labels(labels)

        # First split: separate test set
        sss1 = StratifiedShuffleSplit(
            n_splits=1,
            test_size=self.test_ratio,
            random_state=self.random_state,
        )
        train_val_idx, test_idx = next(sss1.split(X, y))

        # Second split: separate val from train
        val_relative = self.val_ratio / (self.train_ratio + self.val_ratio)
        sss2 = StratifiedShuffleSplit(
            n_splits=1,
            test_size=val_relative,
            random_state=self.random_state,
        )
        train_relative_idx, val_relative_idx = next(
            sss2.split(X[train_val_idx], y[train_val_idx])
        )

        train_idx = train_val_idx[train_relative_idx]
        val_idx = train_val_idx[val_relative_idx]

        # Build SplitArrays
        train_arrays = self._make_split_arrays(
            X[train_idx], labels[train_idx], sample_ids[train_idx],
            sources[train_idx], weathering[train_idx], encoder,
        )
        val_arrays = self._make_split_arrays(
            X[val_idx], labels[val_idx], sample_ids[val_idx],
            sources[val_idx], weathering[val_idx], encoder,
        )
        test_arrays = self._make_split_arrays(
            X[test_idx], labels[test_idx], sample_ids[test_idx],
            sources[test_idx], weathering[test_idx], encoder,
        )

        self._log_split_info(
            'Stratified', train_arrays.labels,
            val_arrays.labels, test_arrays.labels,
        )

        return SplitResult(
            train=train_arrays,
            val=val_arrays,
            test=test_arrays,
            label_encoder=encoder,
            label_decoder=decoder,
            wavenumbers=wavenumbers,
            split_name='stratified',
            metadata={
                'train_ratio': self.train_ratio,
                'val_ratio': self.val_ratio,
                'test_ratio': self.test_ratio,
            },
        )

    # =========================================================================
    # STRATEGY 2: LEAVE-ONE-DATASET-OUT (LODO)
    # =========================================================================

    def lodo_split(
        self,
        df: pd.DataFrame,
        wavenumbers: np.ndarray,
        min_test_samples: int = 20,
    ) -> LODOResult:
        """
        Leave-One-Dataset-Out cross-validation.

        For each unique ``source`` in the DataFrame, hold it out as the
        test set and train on all remaining sources. A validation set is
        carved from the training portion using stratified sampling.

        Parameters
        ----------
        df : pd.DataFrame
            Master DataFrame.
        wavenumbers : np.ndarray
            Wavenumber grid.
        min_test_samples : int
            Skip a fold if the held-out dataset has fewer samples than this.

        Returns
        -------
        LODOResult
            All LODO folds.
        """
        log_stage_header(logger, 'lodo_split', 'Leave-One-Dataset-Out')

        spectral_cols = self._get_spectral_cols(df)
        sources_unique = sorted(df['source'].unique())

        folds: List[SplitResult] = []
        held_out_names: List[str] = []

        for held_out in sources_unique:
            test_mask = df['source'] == held_out
            train_val_mask = ~test_mask

            test_df = df[test_mask]
            train_val_df = df[train_val_mask]

            # Skip if test set too small
            if len(test_df) < min_test_samples:
                logger.info(
                    "LODO: skipping '%s' — only %d samples",
                    held_out, len(test_df),
                )
                continue

            # Ensure all test classes exist in training data
            test_classes = set(test_df['polymer'].unique())
            train_classes = set(train_val_df['polymer'].unique())
            common_classes = test_classes & train_classes

            if not common_classes:
                logger.warning(
                    "LODO: skipping '%s' — no overlapping classes", held_out
                )
                continue

            # Filter to common classes only
            test_df = test_df[test_df['polymer'].isin(common_classes)]
            train_val_df = train_val_df[train_val_df['polymer'].isin(common_classes)]

            # Extract arrays
            X_test, lab_test, sid_test, src_test, wth_test = \
                self._extract_arrays(test_df, spectral_cols)
            X_tv, lab_tv, sid_tv, src_tv, wth_tv = \
                self._extract_arrays(train_val_df, spectral_cols)

            # Common encoder
            all_labels = np.concatenate([lab_tv, lab_test])
            _, encoder, decoder = self._encode_labels(all_labels)

            # Split train_val into train and val
            y_tv = np.array([encoder[l] for l in lab_tv])

            val_size = min(0.15, max(0.05, 100 / len(train_val_df)))

            try:
                sss = StratifiedShuffleSplit(
                    n_splits=1,
                    test_size=val_size,
                    random_state=self.random_state,
                )
                train_idx, val_idx = next(sss.split(X_tv, y_tv))
            except ValueError:
                # If stratified split fails, use random
                rng = np.random.RandomState(self.random_state)
                indices = rng.permutation(len(X_tv))
                val_count = max(1, int(len(X_tv) * val_size))
                val_idx = indices[:val_count]
                train_idx = indices[val_count:]

            # Build SplitArrays
            train = self._make_split_arrays(
                X_tv[train_idx], lab_tv[train_idx], sid_tv[train_idx],
                src_tv[train_idx], wth_tv[train_idx], encoder,
            )
            val = self._make_split_arrays(
                X_tv[val_idx], lab_tv[val_idx], sid_tv[val_idx],
                src_tv[val_idx], wth_tv[val_idx], encoder,
            )
            test = self._make_split_arrays(
                X_test, lab_test, sid_test, src_test, wth_test, encoder,
            )

            fold_name = f"LODO_hold_{held_out}"
            self._log_split_info(fold_name, train.labels, val.labels, test.labels)

            folds.append(SplitResult(
                train=train,
                val=val,
                test=test,
                label_encoder=encoder,
                label_decoder=decoder,
                wavenumbers=wavenumbers,
                split_name=fold_name,
                metadata={
                    'held_out_dataset': held_out,
                    'n_common_classes': len(common_classes),
                    'common_classes': sorted(common_classes),
                },
            ))
            held_out_names.append(held_out)

        logger.info("LODO: created %d folds", len(folds))
        return LODOResult(folds=folds, held_out_names=held_out_names)

    # =========================================================================
    # STRATEGY 3: PRISTINE → WEATHERED DOMAIN SHIFT (FIXED)
    # =========================================================================

    def domain_shift_split(
        self,
        df: pd.DataFrame,
        wavenumbers: np.ndarray,
    ) -> DomainShiftResult:
        """
        Pristine-to-weathered domain shift evaluation.

        Creates:
            1. Base split: train on all pristine, test on all weathered.
            2. Few-shot splits: add 5%, 10%, 20% of weathered to training.
            3. Pristine-only split: within-domain baseline.

        Parameters
        ----------
        df : pd.DataFrame
            Master DataFrame.
        wavenumbers : np.ndarray
            Wavenumber grid.

        Returns
        -------
        DomainShiftResult
            All domain shift splits.
        """
        log_stage_header(
            logger, 'domain_shift_split',
            'Pristine → Weathered domain shift',
        )

        spectral_cols = self._get_spectral_cols(df)

        # Separate pristine and weathered
        pristine_df = df[df['weathering'] == 'pristine'].copy()
        weathered_df = df[df['weathering'] == 'weathered'].copy()

        if pristine_df.empty:
            logger.warning("No pristine samples found for domain shift")
            return DomainShiftResult(
                base_split=None,
                few_shot_splits={},
                pristine_only_split=None,
            )

        if weathered_df.empty:
            logger.warning("No weathered samples found for domain shift")
            return DomainShiftResult(
                base_split=None,
                few_shot_splits={},
                pristine_only_split=self.stratified_split(pristine_df, wavenumbers),
            )

        logger.info(
            "Domain shift: %d pristine, %d weathered samples",
            len(pristine_df), len(weathered_df),
        )

        # Find common classes between pristine and weathered
        common_classes = sorted(
            set(pristine_df['polymer'].unique()) &
            set(weathered_df['polymer'].unique())
        )

        if not common_classes:
            logger.warning("No overlapping classes between pristine and weathered")
            return DomainShiftResult(
                base_split=None,
                few_shot_splits={},
                pristine_only_split=None,
            )

        # FIXED LOGIC: Filter classes with insufficient samples
        # Need at least 2 pristine samples to split train/val, 1 weathered to test
        valid_classes = []
        for cls in common_classes:
            n_pristine = len(pristine_df[pristine_df['polymer'] == cls])
            n_weathered = len(weathered_df[weathered_df['polymer'] == cls])
            if n_pristine >= 2 and n_weathered >= 1:
                valid_classes.append(cls)
            else:
                logger.info(
                    "Domain shift: skipping class '%s' — insufficient samples "
                    "(pristine: %d, weathered: %d)",
                    cls, n_pristine, n_weathered
                )

        if not valid_classes:
            logger.warning(
                "No classes with sufficient samples for domain shift split"
            )
            return DomainShiftResult(
                base_split=None,
                few_shot_splits={},
                pristine_only_split=None,
            )

        logger.info("Valid classes for domain shift: %s", valid_classes)

        # Filter to valid classes
        pristine_df = pristine_df[pristine_df['polymer'].isin(valid_classes)]
        weathered_df = weathered_df[weathered_df['polymer'].isin(valid_classes)]

        # Build encoder from valid classes
        all_labels = np.concatenate([
            pristine_df['polymer'].values,
            weathered_df['polymer'].values,
        ])
        _, encoder, decoder = self._encode_labels(all_labels)

        # Extract arrays
        X_pristine, lab_pristine, sid_pristine, src_pristine, wth_pristine = \
            self._extract_arrays(pristine_df, spectral_cols)
        X_weathered, lab_weathered, sid_weathered, src_weathered, wth_weathered = \
            self._extract_arrays(weathered_df, spectral_cols)

        # --- Base split: train on pristine, test on ALL weathered ---
        # Create a val set from pristine
        y_pristine = np.array([encoder[l] for l in lab_pristine])
        sss = StratifiedShuffleSplit(
            n_splits=1,
            test_size=0.15,
            random_state=self.random_state,
        )
        train_p_idx, val_p_idx = next(sss.split(X_pristine, y_pristine))

        train_base = self._make_split_arrays(
            X_pristine[train_p_idx], lab_pristine[train_p_idx],
            sid_pristine[train_p_idx], src_pristine[train_p_idx],
            wth_pristine[train_p_idx], encoder,
        )
        val_base = self._make_split_arrays(
            X_pristine[val_p_idx], lab_pristine[val_p_idx],
            sid_pristine[val_p_idx], src_pristine[val_p_idx],
            wth_pristine[val_p_idx], encoder,
        )
        test_base = self._make_split_arrays(
            X_weathered, lab_weathered, sid_weathered,
            src_weathered, wth_weathered, encoder,
        )

        base_split = SplitResult(
            train=train_base,
            val=val_base,
            test=test_base,
            label_encoder=encoder,
            label_decoder=decoder,
            wavenumbers=wavenumbers,
            split_name='domain_shift_zero_shot',
            metadata={
                'valid_classes': valid_classes,
                'n_pristine_train': len(train_p_idx),
                'n_weathered_test': len(X_weathered),
            },
        )

        self._log_split_info(
            'Domain Shift (zero-shot)',
            train_base.labels, val_base.labels, test_base.labels,
        )

        # --- Few-shot splits ---
        few_shot_splits: Dict[float, SplitResult] = {}

        rng = np.random.RandomState(self.random_state)

        for ratio in self.few_shot_ratios:
            n_few_shot = max(1, int(len(X_weathered) * ratio))

            # Stratified sampling of weathered data
            y_weathered = np.array([encoder[l] for l in lab_weathered])

            try:
                sss_fs = StratifiedShuffleSplit(
                    n_splits=1,
                    train_size=n_few_shot,
                    random_state=self.random_state,
                )
                fs_idx, remaining_idx = next(sss_fs.split(X_weathered, y_weathered))
            except ValueError:
                # Fallback: random sampling
                indices = rng.permutation(len(X_weathered))
                fs_idx = indices[:n_few_shot]
                remaining_idx = indices[n_few_shot:]

            # Augment training: pristine train + few-shot weathered
            X_train_aug = np.concatenate([
                X_pristine[train_p_idx],
                X_weathered[fs_idx],
            ])
            lab_train_aug = np.concatenate([
                lab_pristine[train_p_idx],
                lab_weathered[fs_idx],
            ])
            sid_train_aug = np.concatenate([
                sid_pristine[train_p_idx],
                sid_weathered[fs_idx],
            ])
            src_train_aug = np.concatenate([
                src_pristine[train_p_idx],
                src_weathered[fs_idx],
            ])
            wth_train_aug = np.concatenate([
                wth_pristine[train_p_idx],
                wth_weathered[fs_idx],
            ])

            train_aug = self._make_split_arrays(
                X_train_aug, lab_train_aug, sid_train_aug,
                src_train_aug, wth_train_aug, encoder,
            )

            # Test on remaining weathered data
            test_remaining = self._make_split_arrays(
                X_weathered[remaining_idx], lab_weathered[remaining_idx],
                sid_weathered[remaining_idx], src_weathered[remaining_idx],
                wth_weathered[remaining_idx], encoder,
            )

            fs_name = f'domain_shift_fewshot_{ratio:.0%}'
            self._log_split_info(
                fs_name, train_aug.labels, val_base.labels, test_remaining.labels,
            )

            few_shot_splits[ratio] = SplitResult(
                train=train_aug,
                val=val_base,
                test=test_remaining,
                label_encoder=encoder,
                label_decoder=decoder,
                wavenumbers=wavenumbers,
                split_name=fs_name,
                metadata={
                    'ratio': ratio,
                    'n_few_shot': n_few_shot,
                    'n_remaining_test': len(remaining_idx),
                },
            )

        # --- Pristine-only baseline ---
        pristine_only = self.stratified_split(pristine_df, wavenumbers)
        pristine_only.split_name = 'pristine_only_baseline'

        return DomainShiftResult(
            base_split=base_split,
            few_shot_splits=few_shot_splits,
            pristine_only_split=pristine_only,
        )

    # =========================================================================
    # CROSS-VALIDATION GENERATOR
    # =========================================================================

    def stratified_kfold(
        self,
        df: pd.DataFrame,
        wavenumbers: np.ndarray,
        n_splits: Optional[int] = None,
    ) -> Generator[SplitResult, None, None]:
        """
        Generate stratified K-fold cross-validation splits.

        Yields one ``SplitResult`` per fold (val is None; test = held-out fold).

        Parameters
        ----------
        df : pd.DataFrame
            Master DataFrame.
        wavenumbers : np.ndarray
            Wavenumber grid.
        n_splits : int, optional
            Number of folds. Defaults to config.experiment.n_splits.

        Yields
        ------
        SplitResult
            One per fold.
        """
        if n_splits is None:
            n_splits = self.config.experiment.n_splits

        spectral_cols = self._get_spectral_cols(df)
        X, labels, sample_ids, sources, weathering = self._extract_arrays(
            df, spectral_cols
        )
        _, encoder, decoder = self._encode_labels(labels)
        y = np.array([encoder[l] for l in labels])

        skf = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            train = self._make_split_arrays(
                X[train_idx], labels[train_idx], sample_ids[train_idx],
                sources[train_idx], weathering[train_idx], encoder,
            )
            test = self._make_split_arrays(
                X[test_idx], labels[test_idx], sample_ids[test_idx],
                sources[test_idx], weathering[test_idx], encoder,
            )

            yield SplitResult(
                train=train,
                val=None,
                test=test,
                label_encoder=encoder,
                label_decoder=decoder,
                wavenumbers=wavenumbers,
                split_name=f'kfold_{fold_idx + 1}_of_{n_splits}',
                metadata={'fold': fold_idx + 1, 'n_splits': n_splits},
            )


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing DataSplitter...")
    print("=" * 60)

    from microplastic_ftir.config import Config

    config = Config()
    splitter = DataSplitter(config)

    # Create synthetic master DataFrame
    np.random.seed(42)
    n = 500
    wavenumbers = np.linspace(400, 4000, 100)

    polymers = np.random.choice(['PE', 'PP', 'PS', 'PET', 'PVC'], size=n, p=[0.3, 0.25, 0.2, 0.15, 0.1])
    sources = np.random.choice(['SLOPP', 'FLOPP', 'Data_Gov'], size=n)
    weathering_status = np.where(
        np.random.rand(n) < 0.3, 'weathered', 'pristine'
    )

    records = []
    for i in range(n):
        record = {
            'sample_id': f'S{i:05d}',
            'source': sources[i],
            'raw_label': polymers[i],
            'polymer': polymers[i],
            'weathering': weathering_status[i],
            'filename': f'file_{i}.txt',
        }
        for j, wn in enumerate(wavenumbers):
            record[f'wn_{wn:.1f}'] = np.random.randn()
        records.append(record)

    df = pd.DataFrame(records)

    # Test 1: Stratified split
    print("\n--- Test 1: Stratified Split ---")
    strat = splitter.stratified_split(df, wavenumbers)
    print(f"  Train: {strat.train.X.shape}, Val: {strat.val.X.shape}, Test: {strat.test.X.shape}")
    print(f"  Classes: {strat.class_names}")
    total = strat.train.X.shape[0] + strat.val.X.shape[0] + strat.test.X.shape[0]
    print(f"  Total samples: {total} (original: {n})")

    # Test 2: LODO
    print("\n--- Test 2: LODO Split ---")
    lodo = splitter.lodo_split(df, wavenumbers)
    print(f"  Folds: {len(lodo)}")
    for name, fold in lodo:
        print(f"    Held out: {name:15s} | "
              f"Train: {fold.train.X.shape[0]:4d}, "
              f"Val: {fold.val.X.shape[0]:4d}, "
              f"Test: {fold.test.X.shape[0]:4d}")

    # Test 3: Domain shift
    print("\n--- Test 3: Domain Shift ---")
    ds = splitter.domain_shift_split(df, wavenumbers)
    if ds.base_split:
        print(f"  Zero-shot — Train: {ds.base_split.train.X.shape[0]}, "
              f"Test: {ds.base_split.test.X.shape[0]}")
        for ratio, fs in sorted(ds.few_shot_splits.items()):
            print(f"  Few-shot {ratio:.0%} — Train: {fs.train.X.shape[0]}, "
                  f"Test: {fs.test.X.shape[0]}")
    else:
        print("  (No weathered data in synthetic test)")

    # Test 4: K-fold
    print("\n--- Test 4: Stratified K-Fold ---")
    for fold in splitter.stratified_kfold(df, wavenumbers, n_splits=3):
        print(f"  {fold.split_name}: Train={fold.train.X.shape[0]}, Test={fold.test.X.shape[0]}")

    print("\n✅ DataSplitter tests passed!")