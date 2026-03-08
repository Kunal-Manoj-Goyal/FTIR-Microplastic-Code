#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Few-Shot Domain Adaptation for FTIR Classification
===================================================

Implements few-shot learning strategies to recover performance
when adapting from pristine to weathered samples.

This addresses Hypothesis H4: Can adding small amounts of weathered
training data recover classification performance?
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from microplastic_ftir.utils.logging_utils import get_logger, log_metric
from microplastic_ftir.models.traditional import get_traditional_model
from microplastic_ftir.evaluation.metrics import compute_all_metrics

logger = get_logger(__name__)


@dataclass
class RecoveryPoint:
    """Single point on the recovery curve."""
    ratio: float
    macro_f1: float
    accuracy: float
    n_weathered_train: int
    n_weathered_test: int
    std_f1: float = 0.0


@dataclass
class RecoveryCurveResult:
    """Complete recovery curve results."""
    points: List[RecoveryPoint]
    ratios: List[float] = field(default_factory=list)
    f1_scores: List[float] = field(default_factory=list)
    accuracies: List[float] = field(default_factory=list)
    pristine_baseline_f1: float = 0.0
    zero_shot_f1: float = 0.0
    best_ratio: float = 0.0
    best_f1: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.points and not self.ratios:
            self.ratios = [p.ratio for p in self.points]
            self.f1_scores = [p.macro_f1 for p in self.points]
            self.accuracies = [p.accuracy for p in self.points]

            if self.f1_scores:
                best_idx = np.argmax(self.f1_scores)
                self.best_ratio = self.ratios[best_idx]
                self.best_f1 = self.f1_scores[best_idx]


class FewShotAdapter:
    """
    Few-shot domain adaptation via strategic data augmentation.

    Parameters
    ----------
    config : Config
        Project configuration.
    ratios : list of float
        Fractions of weathered data to add (e.g., [0.05, 0.10, 0.20]).
    n_repeats : int
        Number of random repeats for each ratio (for stability).
    random_state : int
        Random seed.
    """

    def __init__(
        self,
        config: 'Config',
        ratios: Optional[List[float]] = None,
        n_repeats: int = 3,
        random_state: int = 42,
    ):
        self.config = config
        self.ratios = ratios or [0.05, 0.10, 0.20]
        self.n_repeats = n_repeats
        self.random_state = random_state

    def run_recovery_experiment(
        self,
        model_name: str,
        X_pristine_train: np.ndarray,
        y_pristine_train: np.ndarray,
        X_weathered: np.ndarray,
        y_weathered: np.ndarray,
        X_pristine_val: Optional[np.ndarray] = None,
        y_pristine_val: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None,
    ) -> RecoveryCurveResult:
        """
        Run the few-shot recovery experiment.

        For each ratio:
            1. Sample that fraction of weathered data for training
            2. Use remaining weathered data for testing
            3. Train model on pristine + few-shot weathered
            4. Evaluate on held-out weathered test set

        Parameters
        ----------
        model_name : str
            Name of the model to use.
        X_pristine_train : np.ndarray
            Pristine training features.
        y_pristine_train : np.ndarray
            Pristine training labels.
        X_weathered : np.ndarray
            All weathered features.
        y_weathered : np.ndarray
            All weathered labels.
        X_pristine_val : np.ndarray, optional
            Pristine validation features (for early stopping).
        y_pristine_val : np.ndarray, optional
            Pristine validation labels.
        class_names : list of str, optional
            Class names for metrics.

        Returns
        -------
        RecoveryCurveResult
        """
        logger.info("=" * 60)
        logger.info("Few-Shot Recovery Experiment: %s", model_name)
        logger.info("  Pristine train: %d samples", len(X_pristine_train))
        logger.info("  Weathered total: %d samples", len(X_weathered))
        logger.info("  Ratios: %s", self.ratios)
        logger.info("  Repeats: %d", self.n_repeats)
        logger.info("=" * 60)

        # Ensure we have enough weathered samples per class
        unique_classes, class_counts = np.unique(y_weathered, return_counts=True)
        min_samples_per_class = class_counts.min()
        logger.info("  Min weathered samples per class: %d", min_samples_per_class)

        points = []
        rng = np.random.RandomState(self.random_state)

        for ratio in self.ratios:
            logger.info("\nRatio %.1f%%: processing...", ratio * 100)

            repeat_f1s = []
            repeat_accs = []

            for repeat_idx in range(self.n_repeats):
                try:
                    # Calculate how many weathered samples to use for training
                    n_few_shot = max(1, int(len(X_weathered) * ratio))

                    # IMPORTANT: Ensure we don't use all weathered data for training
                    # Leave at least 20% for testing
                    max_train = int(len(X_weathered) * 0.8)
                    n_few_shot = min(n_few_shot, max_train)

                    # Stratified sampling of weathered data
                    try:
                        sss = StratifiedShuffleSplit(
                            n_splits=1,
                            train_size=n_few_shot,
                            random_state=self.random_state + repeat_idx,
                        )
                        train_idx, test_idx = next(sss.split(X_weathered, y_weathered))
                    except ValueError:
                        # Fallback to random if stratified fails
                        indices = rng.permutation(len(X_weathered))
                        train_idx = indices[:n_few_shot]
                        test_idx = indices[n_few_shot:]

                    # Ensure test set is not empty
                    if len(test_idx) < 5:
                        logger.warning("  Repeat %d: test set too small, skipping", repeat_idx)
                        continue

                    # Build augmented training set
                    X_train_aug = np.concatenate([X_pristine_train, X_weathered[train_idx]])
                    y_train_aug = np.concatenate([y_pristine_train, y_weathered[train_idx]])

                    # Test on held-out weathered
                    X_test = X_weathered[test_idx]
                    y_test = y_weathered[test_idx]

                    # Verify class coverage
                    train_classes = set(np.unique(y_train_aug))
                    test_classes = set(np.unique(y_test))

                    if not test_classes.issubset(train_classes):
                        missing = test_classes - train_classes
                        logger.warning("  Repeat %d: missing classes in train: %s", repeat_idx, missing)
                        # Filter test to only include classes in train
                        mask = np.isin(y_test, list(train_classes))
                        X_test = X_test[mask]
                        y_test = y_test[mask]

                        if len(y_test) < 5:
                            continue

                    # Train model
                    model = get_traditional_model(model_name, config=self.config)
                    model.fit(X_train_aug, y_train_aug)

                    # Evaluate
                    y_pred = model.predict(X_test)
                    y_proba = model.predict_proba(X_test)

                    metrics = compute_all_metrics(
                        y_test, y_pred, y_proba,
                        class_names=class_names,
                    )

                    repeat_f1s.append(metrics.macro_f1)
                    repeat_accs.append(metrics.accuracy)

                except Exception as e:
                    logger.warning("  Repeat %d failed: %s", repeat_idx, e)
                    continue

            # Aggregate results across repeats
            if repeat_f1s:
                mean_f1 = np.mean(repeat_f1s)
                std_f1 = np.std(repeat_f1s)
                mean_acc = np.mean(repeat_accs)

                point = RecoveryPoint(
                    ratio=ratio,
                    macro_f1=mean_f1,
                    accuracy=mean_acc,
                    n_weathered_train=n_few_shot,
                    n_weathered_test=len(test_idx),
                    std_f1=std_f1,
                )
                points.append(point)

                log_metric(
                    logger, f'{model_name} ratio={ratio:.0%}',
                    mean_f1, context='macro_f1'
                )
                logger.info(
                    "  Result: F1=%.4f ± %.4f, Acc=%.4f, "
                    "train=%d, test=%d",
                    mean_f1, std_f1, mean_acc, n_few_shot, len(test_idx)
                )
            else:
                logger.warning("  No successful repeats for ratio %.1f%%", ratio * 100)

        # Build result
        result = RecoveryCurveResult(
            points=points,
            metadata={
                'model_name': model_name,
                'n_pristine_train': len(X_pristine_train),
                'n_weathered_total': len(X_weathered),
                'ratios': self.ratios,
                'n_repeats': self.n_repeats,
            }
        )

        return result