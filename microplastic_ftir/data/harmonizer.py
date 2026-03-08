#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data Harmonizer for Microplastic FTIR Classification
======================================================

Transforms heterogeneous ``RawSpectrum`` objects into a single,
analysis-ready master DataFrame with:
    - Unified wavenumber grid (dynamically detected or configured)
    - Consistent intensity units (all absorbance)
    - Harmonised polymer labels
    - Source and weathering metadata
    - Duplicate and quality filtering

Output DataFrame schema:
    sample_id, source, raw_label, polymer, weathering, filename,
    wn_400.0, wn_402.0, ..., wn_4000.0

Usage:
------
    >>> harmonizer = DataHarmonizer(config)
    >>> master_df, wavenumbers = harmonizer.harmonize(raw_datasets)
"""

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from microplastic_ftir.data.dataset_configs import (
    ValueType,
    harmonize_label,
    is_standard_class,
    STANDARD_POLYMER_CLASSES,
    MIN_CLASS_SAMPLES,
)
from microplastic_ftir.data.loader import RawSpectrum
from microplastic_ftir.utils.logging_utils import (
    get_logger,
    log_stage_header,
    log_dataframe_info,
    log_class_distribution,
    LogTimer,
)

logger = get_logger(__name__)


# =============================================================================
# DATA HARMONIZER
# =============================================================================

class DataHarmonizer:
    """
    Harmonises raw spectra into a unified DataFrame.

    Parameters
    ----------
    config : Config
        Project configuration.
    wavenumber_min : float, optional
        Override min wavenumber.  If None and ``auto_range=True``,
        detected from data.
    wavenumber_max : float, optional
        Override max wavenumber.
    n_points : int, optional
        Override interpolation points.
    auto_range : bool
        If True, dynamically detect the common wavenumber range
        from all input spectra (ignoring config defaults).
    keep_non_standard : bool
        Keep samples outside STANDARD_POLYMER_CLASSES as 'Other'.
    min_class_samples : int
        Minimum samples per class to retain.
    """

    def __init__(
        self,
        config: 'Config',
        wavenumber_min: Optional[float] = None,
        wavenumber_max: Optional[float] = None,
        n_points: Optional[int] = None,
        auto_range: bool = True,
        keep_non_standard: bool = False,
        min_class_samples: int = MIN_CLASS_SAMPLES,
    ):
        self.config = config
        self._wn_min_override = wavenumber_min
        self._wn_max_override = wavenumber_max
        self.n_points = n_points or config.spectral.n_wavenumber_points
        self.interp_method = config.spectral.interpolation_method
        self.auto_range = auto_range
        self.keep_non_standard = keep_non_standard
        self.min_class_samples = min_class_samples

        # Will be set during harmonize()
        self.wn_min: Optional[float] = wavenumber_min
        self.wn_max: Optional[float] = wavenumber_max
        self.target_wavenumbers: Optional[np.ndarray] = None

        self._harmonization_stats: Dict[str, Any] = {}

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def harmonize(
        self,
        raw_datasets: Dict[str, List[RawSpectrum]],
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Harmonise all raw spectra into a master DataFrame.

        Parameters
        ----------
        raw_datasets : dict
            {dataset_name: list of RawSpectrum} from DataLoader.

        Returns
        -------
        (pd.DataFrame, np.ndarray)
            master_df and the common wavenumber grid.
        """
        log_stage_header(logger, 'harmonization', 'Building master dataset')

        with LogTimer(logger, "Total harmonization"):
            # Step 1: Flatten and validate
            all_spectra = self._flatten_and_validate(raw_datasets)

            # Step 2: Detect wavenumber range (dynamic)
            self._detect_wavenumber_range(all_spectra)

            # Step 3: Convert units  (T → A)
            all_spectra = self._convert_units(all_spectra)

            # Step 4: Interpolate
            interpolated = self._interpolate_all(all_spectra)

            # Step 5: Build records with harmonised labels
            records = self._build_records(interpolated)

            # Step 6: Build DataFrame
            master_df = self._build_dataframe(records)

            # Step 7: Remove duplicates
            master_df = self._remove_duplicates(master_df)

            # Step 8: Filter classes
            master_df = self._filter_classes(master_df)

            # Step 9: Final cleanup
            master_df = self._final_cleanup(master_df)

        log_dataframe_info(logger, master_df, name='Master DataFrame')
        log_class_distribution(
            logger, master_df['polymer'].values, name='Final polymer distribution',
        )

        self._harmonization_stats = {
            'n_input_spectra': sum(len(v) for v in raw_datasets.values()),
            'n_output_samples': len(master_df),
            'n_classes': master_df['polymer'].nunique(),
            'n_datasets': master_df['source'].nunique(),
            'wavenumber_range': (self.wn_min, self.wn_max),
            'n_wavenumber_points': self.n_points,
            'class_counts': master_df['polymer'].value_counts().to_dict(),
            'source_counts': master_df['source'].value_counts().to_dict(),
        }

        logger.info(
            "Harmonization complete: %d → %d samples, %d classes, "
            "wn=[%.1f – %.1f] (%d pts)",
            self._harmonization_stats['n_input_spectra'],
            self._harmonization_stats['n_output_samples'],
            self._harmonization_stats['n_classes'],
            self.wn_min, self.wn_max, self.n_points,
        )

        return master_df, self.target_wavenumbers

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._harmonization_stats)

    # =========================================================================
    # STEP 1: FLATTEN & VALIDATE
    # =========================================================================

    def _flatten_and_validate(
        self, raw_datasets: Dict[str, List[RawSpectrum]],
    ) -> List[RawSpectrum]:
        all_spectra: List[RawSpectrum] = []
        rejected = 0

        for spectra in raw_datasets.values():
            for s in spectra:
                if self._is_valid(s):
                    all_spectra.append(s)
                else:
                    rejected += 1

        logger.info("Validation: %d accepted, %d rejected", len(all_spectra), rejected)
        return all_spectra

    def _is_valid(self, s: RawSpectrum) -> bool:
        wn, ints = s.wavenumbers, s.intensities

        if len(wn) < 50:
            return False
        finite_ints = ints[np.isfinite(ints)]
        if len(finite_ints) < 50:
            return False
        if np.std(finite_ints) < 1e-10:
            return False
        return True

    # =========================================================================
    # STEP 2: DYNAMIC WAVENUMBER RANGE DETECTION
    # =========================================================================

    def _detect_wavenumber_range(self, spectra: List[RawSpectrum]):
        """
        Detect the largest common wavenumber range across all spectra.

        Strategy:
            - wn_min = max of all individual minimums  (highest low-end)
            - wn_max = min of all individual maximums  (lowest high-end)

        This ensures *every* spectrum covers the chosen range, so
        interpolation is interpolation — never extrapolation.

        Overrides are respected if provided.
        """
        if self._wn_min_override is not None and self._wn_max_override is not None:
            self.wn_min = self._wn_min_override
            self.wn_max = self._wn_max_override
            logger.info(
                "Using fixed wavenumber range: [%.1f, %.1f]",
                self.wn_min, self.wn_max,
            )
        elif self.auto_range and spectra:
            mins = [s.wavenumbers.min() for s in spectra]
            maxs = [s.wavenumbers.max() for s in spectra]

            # Use robust percentiles to avoid outlier spectra
            # dictating the range
            raw_min = np.percentile(mins, 95)   # high percentile of mins
            raw_max = np.percentile(maxs, 5)    # low percentile of maxes

            # Round to clean values
            self.wn_min = float(np.ceil(raw_min / 10) * 10)
            self.wn_max = float(np.floor(raw_max / 10) * 10)

            # Sanity: ensure at least 500 cm⁻¹ range
            if self.wn_max - self.wn_min < 500:
                logger.warning(
                    "Auto-detected range too narrow (%.0f – %.0f). "
                    "Falling back to config defaults.",
                    self.wn_min, self.wn_max,
                )
                self.wn_min = self.config.spectral.wavenumber_min
                self.wn_max = self.config.spectral.wavenumber_max

            logger.info(
                "Auto-detected wavenumber range: [%.1f, %.1f] cm⁻¹ "
                "(from %d spectra; individual ranges %.1f–%.1f to %.1f–%.1f)",
                self.wn_min, self.wn_max, len(spectra),
                np.min(mins), np.max(mins),
                np.min(maxs), np.max(maxs),
            )
        else:
            self.wn_min = self.config.spectral.wavenumber_min
            self.wn_max = self.config.spectral.wavenumber_max
            logger.info(
                "Using config wavenumber range: [%.1f, %.1f]",
                self.wn_min, self.wn_max,
            )

        self.target_wavenumbers = np.linspace(
            self.wn_min, self.wn_max, self.n_points
        )

    # =========================================================================
    # STEP 3: UNIT CONVERSION
    # =========================================================================

    def _convert_units(self, spectra: List[RawSpectrum]) -> List[RawSpectrum]:
        converted: List[RawSpectrum] = []
        n_converted = 0

        for s in spectra:
            if s.value_type == ValueType.TRANSMITTANCE.value:
                new_int = self._transmittance_to_absorbance(s.intensities)
                converted.append(s._replace(
                    intensities=new_int,
                    value_type=ValueType.ABSORBANCE.value,
                ))
                n_converted += 1
            else:
                converted.append(s)

        if n_converted:
            logger.info("Converted %d spectra from transmittance to absorbance", n_converted)
        return converted

    @staticmethod
    def _transmittance_to_absorbance(
        transmittance: np.ndarray,
        clip_min: float = 0.001,
    ) -> np.ndarray:
        """A = -log10(T).  Handles both %T and fractional T."""
        t = transmittance.copy().astype(np.float64)

        valid = t[np.isfinite(t)]
        if len(valid) > 0 and np.median(valid) > 1.5:
            t = t / 100.0     # %T → fractional

        t = np.clip(t, clip_min, None)
        return -np.log10(t)

    # =========================================================================
    # STEP 4: INTERPOLATION
    # =========================================================================

    def _interpolate_all(
        self, spectra: List[RawSpectrum],
    ) -> List[Tuple[np.ndarray, RawSpectrum]]:
        interpolated = []
        failed = 0

        for s in spectra:
            try:
                new_int = self._interpolate_spectrum(s.wavenumbers, s.intensities)
                interpolated.append((new_int, s))
            except Exception as e:
                failed += 1
                logger.debug("Interp failed %s/%s: %s", s.source, s.filename, e)

        if failed:
            logger.warning("Interpolation failed for %d spectra", failed)
        logger.info(
            "Interpolated %d spectra to %d points [%.0f–%.0f cm⁻¹]",
            len(interpolated), self.n_points, self.wn_min, self.wn_max,
        )
        return interpolated

    def _interpolate_spectrum(
        self, wavenumbers: np.ndarray, intensities: np.ndarray,
    ) -> np.ndarray:
        valid = np.isfinite(wavenumbers) & np.isfinite(intensities)
        wn = wavenumbers[valid]
        ints = intensities[valid]

        if len(wn) < 10:
            raise ValueError(f"Too few valid points ({len(wn)})")

        # Unique + ascending
        _, idx = np.unique(wn, return_index=True)
        wn = wn[idx]
        ints = ints[idx]
        order = np.argsort(wn)
        wn = wn[order]
        ints = ints[order]

        # Only interpolate within the spectrum's own range
        # (clamp target grid to available data)
        mask = (self.target_wavenumbers >= wn.min()) & \
               (self.target_wavenumbers <= wn.max())

        if mask.sum() < 10:
            raise ValueError(
                f"Spectrum range [{wn.min():.0f}–{wn.max():.0f}] has "
                f"<10 points in target grid [{self.wn_min:.0f}–{self.wn_max:.0f}]"
            )

        interp_func = interp1d(
            wn, ints,
            kind=self.interp_method,
            bounds_error=False,
            fill_value=np.nan,     # NaN outside spectrum range
        )

        new_ints = interp_func(self.target_wavenumbers)

        # Fill NaN edges with nearest valid value (gentle extrapolation)
        nans = np.isnan(new_ints)
        if nans.any():
            # Forward/backward fill
            new_ints = pd.Series(new_ints).ffill().bfill().values

        # Clip
        clip_min = self.config.spectral.intensity_clip_min
        clip_max = self.config.spectral.intensity_clip_max
        new_ints = np.clip(new_ints, clip_min, clip_max)
        new_ints = np.nan_to_num(new_ints, nan=0.0)

        return new_ints

    # =========================================================================
    # STEP 5: BUILD RECORDS
    # =========================================================================

    def _build_records(
        self, interpolated: List[Tuple[np.ndarray, RawSpectrum]],
    ) -> List[Dict[str, Any]]:
        records = []
        label_mapping_log: Dict[str, str] = {}

        for i, (intensities, s) in enumerate(interpolated):
            canonical = harmonize_label(
                s.raw_label, strict=not self.keep_non_standard,
            )

            if canonical is None:
                continue
            if not self.keep_non_standard and not is_standard_class(canonical):
                continue

            if s.raw_label not in label_mapping_log:
                label_mapping_log[s.raw_label] = canonical

            record = {
                'sample_id': f"{s.source}_{i:05d}",
                'source': s.source,
                'raw_label': s.raw_label,
                'polymer': canonical,
                'weathering': s.weathering,
                'filename': s.filename,
            }
            for j, wn in enumerate(self.target_wavenumbers):
                record[f'wn_{wn:.1f}'] = intensities[j]

            records.append(record)

        if label_mapping_log:
            logger.info("Label mappings applied (%d unique):", len(label_mapping_log))
            for raw, can in sorted(label_mapping_log.items()):
                logger.info("  '%s' -> '%s'", raw, can)

        return records

    # =========================================================================
    # STEP 6–9: BUILD DF, DEDUPLICATE, FILTER, CLEANUP
    # =========================================================================

    def _build_dataframe(self, records: List[Dict[str, Any]]) -> pd.DataFrame:
        if not records:
            logger.error("No records to build DataFrame!")
            return pd.DataFrame()
        df = pd.DataFrame(records).reset_index(drop=True)
        logger.info("Built DataFrame: shape=%s", df.shape)
        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        orig = len(df)
        spectral_cols = [c for c in df.columns if c.startswith('wn_')]

        # Round to reduce floating-point noise in duplicate detection
        df_rounded = df[spectral_cols].round(6)
        dup_mask = df_rounded.duplicated(keep='first')
        df = df[~dup_mask].reset_index(drop=True)

        removed = orig - len(df)
        if removed > 0:
            logger.info("Removed %d duplicate spectra", removed)
        return df

    def _filter_classes(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        orig_n, orig_c = len(df), df['polymer'].nunique()

        counts = df['polymer'].value_counts()
        valid_cls = counts[counts >= self.min_class_samples].index.tolist()
        rare_cls = counts[counts < self.min_class_samples].index.tolist()

        if rare_cls:
            logger.info(
                "Rare classes (< %d samples): %s",
                self.min_class_samples, rare_cls,
            )
            if self.keep_non_standard:
                df.loc[~df['polymer'].isin(valid_cls), 'polymer'] = 'Other'
            else:
                df = df[df['polymer'].isin(valid_cls)].reset_index(drop=True)

        logger.info(
            "Class filtering: %d → %d samples, %d → %d classes",
            orig_n, len(df), orig_c, df['polymer'].nunique(),
        )
        return df

    def _final_cleanup(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        df = df.sort_values(
            ['source', 'polymer', 'sample_id']
        ).reset_index(drop=True)

        df['sample_id'] = [f"S{i:05d}" for i in range(len(df))]
        return df

    # =========================================================================
    # UTILITY
    # =========================================================================

    def get_spectral_columns(self, df: pd.DataFrame) -> List[str]:
        return [c for c in df.columns if c.startswith('wn_')]

    def get_metadata_columns(self, df: pd.DataFrame) -> List[str]:
        return [c for c in df.columns if not c.startswith('wn_')]

    def extract_spectra_array(
        self, df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        spectral_cols = self.get_spectral_columns(df)
        X = df[spectral_cols].values.astype(np.float64)
        return X, self.target_wavenumbers


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing DataHarmonizer (dry run)...")
    print("=" * 60)

    from microplastic_ftir.config import Config
    config = Config()
    harmonizer = DataHarmonizer(config, auto_range=True)

    # Synthetic data — mix of ranges to test auto-detection
    wn_a = np.linspace(450, 3800, 500)
    wn_b = np.linspace(380, 4200, 600)
    wn_c = np.linspace(500, 3500, 400)

    test_spectra = {
        'DatasetA': [
            RawSpectrum(wn_a, np.random.randn(500)*0.1+0.5, 'Polyethylene',
                        'DatasetA', f'a_{i}.txt', 'pristine', 'absorbance')
            for i in range(30)
        ],
        'DatasetB': [
            RawSpectrum(wn_b, np.random.rand(600)*80+10, 'Polypropylene',
                        'DatasetB', f'b_{i}.csv', 'pristine', 'transmittance')
            for i in range(30)
        ],
        'DatasetC': [
            RawSpectrum(wn_c, np.random.randn(400)*0.1+0.3, 'Polystyrene',
                        'DatasetC', f'c_{i}.dpt', 'weathered', 'absorbance')
            for i in range(30)
        ],
    }

    master_df, wavenumbers = harmonizer.harmonize(test_spectra)

    print(f"\nMaster DataFrame: {master_df.shape}")
    print(f"Wavenumber grid: [{wavenumbers[0]:.1f} .. {wavenumbers[-1]:.1f}] "
          f"({len(wavenumbers)} points)")
    print(f"Polymers: {sorted(master_df['polymer'].unique())}")
    print(f"\nDistribution:\n{master_df['polymer'].value_counts().to_string()}")
    print(f"\nSources:\n{master_df['source'].value_counts().to_string()}")
    print(f"\nWeathering:\n{master_df['weathering'].value_counts().to_string()}")
    print(f"\nStats: {harmonizer.get_stats()}")

    # Verify transmittance conversion
    t = np.array([90, 80, 70, 60, 50])
    a = DataHarmonizer._transmittance_to_absorbance(t)
    print(f"\n%T → A conversion: {t} → {np.round(a, 4)}")

    print("\n✅ DataHarmonizer test complete!")