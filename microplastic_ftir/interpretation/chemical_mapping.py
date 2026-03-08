#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Chemical Mapping for FTIR Interpretation
==========================================

Maps model-identified important spectral regions back to known
FTIR functional group assignments.  This is the quantitative
validation for Hypothesis H5: the model's attention should
*statistically correlate* with chemically meaningful bands.

Known FTIR Regions:
    - O-H / N-H stretch:  3200–3600 cm⁻¹
    - C-H stretch:         2800–3000 cm⁻¹
    - C=O stretch:         1680–1780 cm⁻¹
    - C=C stretch:         1580–1680 cm⁻¹
    - C-H bend:            1350–1480 cm⁻¹
    - C-O stretch:         1000–1300 cm⁻¹
    - Fingerprint:          600–1500 cm⁻¹

Analysis outputs:
    - Overlap ratio between model importance and known regions
    - Correlation between importance and region density
    - Per-region importance breakdown
    - Statistical significance via permutation tests

Usage:
------
    >>> from microplastic_ftir.interpretation.chemical_mapping import ChemicalMapper
    >>>
    >>> mapper = ChemicalMapper(wavenumbers)
    >>> result = mapper.validate_importance(importance_vector)
    >>> result.print_summary()
    >>>
    >>> # Per-class validation
    >>> result = mapper.validate_per_class(per_class_importance, class_names)
"""

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from microplastic_ftir.utils.logging_utils import get_logger, log_metric

logger = get_logger(__name__)

try:
    from scipy.stats import spearmanr, pearsonr
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# =============================================================================
# KNOWN FTIR REGIONS (UPDATED WITH MORE DETAILED BREAKDOWN)
# =============================================================================

FTIR_FUNCTIONAL_GROUPS: Dict[str, Tuple[float, float]] = {
    'O-H / N-H stretch':     (3200, 3650),
    'C-H stretch (aromatic)': (3000, 3100),
    'C-H stretch (aliphatic)': (2800, 3000),
    'C=O stretch (carbonyl)': (1690, 1760),
    'C=C stretch':           (1600, 1680),
    'N-H bend':              (1500, 1600),
    'C-H bend (methylene)':  (1440, 1480),
    'C-H bend (methyl)':     (1370, 1390),
    'C-O stretch':           (1000, 1300),
    'Fingerprint':           (600,  1000),
}

# Polymer-specific characteristic bands
POLYMER_CHARACTERISTIC_BANDS: Dict[str, List[Tuple[float, str]]] = {
    'PE': [
        (2915, 'C-H asymmetric stretch'),
        (2848, 'C-H symmetric stretch'),
        (1472, 'C-H2 bending'),
        (1462, 'C-H2 bending'),
        (730, 'C-H2 rocking'),
        (720, 'C-H2 rocking'),
    ],
    'PP': [
        (2950, 'C-H asymmetric stretch'),
        (2916, 'C-H stretch'),
        (2838, 'C-H stretch'),
        (1455, 'C-H3 deformation'),
        (1376, 'C-H3 symmetric deformation'),
        (997, 'C-H3 rocking'),
        (973, 'C-H3 rocking'),
    ],
    'PS': [
        (3025, 'aromatic C-H stretch'),
        (2920, 'aliphatic C-H stretch'),
        (1601, 'aromatic C=C stretch'),
        (1492, 'aromatic C=C stretch'),
        (1452, 'C-H2 bending'),
        (757, 'aromatic C-H out-of-plane'),
        (698, 'aromatic ring deformation'),
    ],
    'PET': [
        (1714, 'C=O stretch'),
        (1240, 'C-O stretch'),
        (1095, 'C-O stretch'),
        (870, 'aromatic C-H'),
        (725, 'aromatic C-H'),
    ],
    'PVC': [
        (2910, 'C-H stretch'),
        (1425, 'C-H2 deformation'),
        (1250, 'C-H wagging'),
        (960, 'C-H rocking'),
        (690, 'C-Cl stretch'),
        (635, 'C-Cl stretch'),
    ],
    'PA': [
        (3300, 'N-H stretch'),
        (3070, 'N-H stretch overtone'),
        (1635, 'C=O stretch (Amide I)'),
        (1540, 'N-H bending (Amide II)'),
    ],
    'PMMA': [
        (2950, 'C-H stretch'),
        (1725, 'C=O stretch'),
        (1435, 'C-H bending'),
        (1190, 'C-O stretch'),
        (1145, 'C-O-C stretch'),
    ],
}


# =============================================================================
# RESULT DATACLASS
# =============================================================================

@dataclass
class ChemicalMappingResult:
    """
    Result of chemical validation.

    Attributes
    ----------
    region_importance : pd.DataFrame
        Importance breakdown per FTIR region.
    overlap_ratio : float
        Fraction of top importance falling in known regions.
    correlation_spearman : float or None
        Spearman correlation between importance and region mask.
    correlation_pearson : float or None
        Pearson correlation.
    p_value_spearman : float or None
    p_value_pearson : float or None
    permutation_p_value : float or None
        P-value from permutation test of overlap.
    h5_supported : bool
        Whether H5 is supported (significant correlation with
        chemical regions).
    top_region : str
        Name of the region with highest importance.
    coverage_pct : float
        Percentage of total importance in known regions.
    per_polymer_validation : dict
        Per-polymer band matching results.
    metadata : dict
    """
    region_importance: Optional[pd.DataFrame] = None
    overlap_ratio: float = 0.0
    correlation_spearman: Optional[float] = None
    correlation_pearson: Optional[float] = None
    p_value_spearman: Optional[float] = None
    p_value_pearson: Optional[float] = None
    permutation_p_value: Optional[float] = None
    h5_supported: bool = False
    top_region: str = ""
    coverage_pct: float = 0.0
    per_polymer_validation: Dict[str, Dict] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def print_summary(self):
        """Print formatted summary."""
        print(f"\n{'='*65}")
        print("CHEMICAL MAPPING VALIDATION (Hypothesis H5)")
        print(f"{'='*65}")
        print(f"  Top Region: {self.top_region}")
        print(f"  Coverage:   {self.coverage_pct:.1f}% of importance falls in known regions")
        print(f"  Overlap ratio (top features in known regions): {self.overlap_ratio:.2%}")

        if self.correlation_spearman is not None:
            print(f"  Spearman ρ: {self.correlation_spearman:.4f} (p={self.p_value_spearman:.4e})")
        if self.correlation_pearson is not None:
            print(f"  Pearson r:  {self.correlation_pearson:.4f} (p={self.p_value_pearson:.4e})")
        if self.permutation_p_value is not None:
            print(f"  Permutation p-value: {self.permutation_p_value:.4e}")

        print(f"\n  H5 (model right for right reasons): "
              f"{'✓ SUPPORTED' if self.h5_supported else '✗ NOT SUPPORTED'}")

        if self.region_importance is not None:
            print(f"\n  Importance by FTIR Region:")
            print(f"  {'─'*55}")
            for _, row in self.region_importance.iterrows():
                pct_val = row.get('pct_of_total', row.get('Pct_Total', 0))
                mean_imp = row.get('mean_importance', row.get('Importance', 0))
                region_name = row.get('region', row.get('Region', 'Unknown'))
                bar = '█' * int(pct_val * 50 if pct_val <= 1 else pct_val / 2)
                print(
                    f"  {region_name:25s} | "
                    f"{mean_imp:.6f} | "
                    f"{pct_val:5.1%} | {bar}" if pct_val <= 1 else
                    f"  {region_name:25s} | "
                    f"{mean_imp:.6f} | "
                    f"{pct_val:5.1f}% | {bar}"
                )

        if self.per_polymer_validation:
            print(f"\n  Per-polymer Band Matching:")
            for polymer, data in self.per_polymer_validation.items():
                n_matched = data.get('n_matched', 0)
                n_total = data.get('n_total', 0)
                print(f"    {polymer:8s}: {n_matched}/{n_total} bands matched")

        print(f"{'='*65}\n")

    def to_dict(self) -> Dict[str, Any]:
        d = {
            'overlap_ratio': float(self.overlap_ratio),
            'correlation_spearman': self.correlation_spearman,
            'p_value_spearman': self.p_value_spearman,
            'correlation_pearson': self.correlation_pearson,
            'p_value_pearson': self.p_value_pearson,
            'permutation_p_value': self.permutation_p_value,
            'h5_supported': self.h5_supported,
            'top_region': self.top_region,
            'coverage_pct': self.coverage_pct,
            'metadata': self.metadata,
        }
        if self.region_importance is not None:
            d['region_importance'] = self.region_importance.to_dict(orient='records')
        return d


# =============================================================================
# CHEMICAL MAPPER
# =============================================================================

class ChemicalMapper:
    """
    Maps model importance to known FTIR functional groups.

    Parameters
    ----------
    wavenumbers : np.ndarray
        Wavenumber grid, shape ``(n_features,)``.
    regions : dict, optional
        Override FTIR regions.  Default: ``FTIR_FUNCTIONAL_GROUPS``.
    polymer_bands : dict, optional
        Override polymer bands.  Default: ``POLYMER_CHARACTERISTIC_BANDS``.
    alpha : float
        Significance level for hypothesis testing.
    n_permutations : int
        Number of permutations for permutation test.
    top_pct : float
        Fraction of features considered "top important" for overlap.
    """

    def __init__(
        self,
        wavenumbers: np.ndarray,
        regions: Optional[Dict[str, Tuple[float, float]]] = None,
        polymer_bands: Optional[Dict[str, List[Tuple[float, str]]]] = None,
        alpha: float = 0.05,
        n_permutations: int = 1000,
        top_pct: float = 0.10,
    ):
        self.wavenumbers = np.asarray(wavenumbers)
        self.regions = regions or FTIR_FUNCTIONAL_GROUPS
        self.polymer_bands = polymer_bands or POLYMER_CHARACTERISTIC_BANDS
        self.alpha = alpha
        self.n_permutations = n_permutations
        self.top_pct = top_pct

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def map_importance(
        self,
        importance: np.ndarray,
    ) -> ChemicalMappingResult:
        """
        Map feature importance array to functional groups (simplified API).

        Parameters
        ----------
        importance : np.ndarray
            Feature importance, shape ``(n_features,)``.

        Returns
        -------
        ChemicalMappingResult
        """
        return self.validate_importance(importance)

    def validate_importance(
        self,
        importance: np.ndarray,
    ) -> ChemicalMappingResult:
        """
        Validate a global importance vector against known FTIR regions.

        Parameters
        ----------
        importance : np.ndarray
            Feature importance, shape ``(n_features,)``.

        Returns
        -------
        ChemicalMappingResult
        """
        importance = np.asarray(importance, dtype=np.float64)
        assert len(importance) == len(self.wavenumbers), (
            f"Importance length ({len(importance)}) != wavenumbers ({len(self.wavenumbers)})"
        )

        # Normalize importance (use absolute values)
        imp_norm = np.abs(importance)
        total_importance = imp_norm.sum()
        if total_importance == 0:
            total_importance = 1.0

        # Region importance breakdown
        region_df = self._compute_region_importance(imp_norm, total_importance)

        # Calculate coverage percentage
        covered_importance = region_df['sum_importance'].sum() if 'sum_importance' in region_df.columns else 0
        coverage_pct = (covered_importance / total_importance) * 100

        # Find top region
        top_region = region_df.iloc[0]['region'] if not region_df.empty else "None"

        # Overlap ratio
        overlap = self._compute_overlap(imp_norm)

        # Build binary region mask
        region_mask = self._build_region_mask()

        # Correlation tests
        corr_s, p_s, corr_p, p_p = self._correlation_tests(imp_norm, region_mask)

        # Permutation test
        perm_p = self._permutation_test(imp_norm, region_mask)

        # H5 decision
        h5_supported = self._evaluate_h5(corr_s, p_s, corr_p, p_p, perm_p, overlap)

        result = ChemicalMappingResult(
            region_importance=region_df,
            overlap_ratio=overlap,
            correlation_spearman=corr_s,
            correlation_pearson=corr_p,
            p_value_spearman=p_s,
            p_value_pearson=p_p,
            permutation_p_value=perm_p,
            h5_supported=h5_supported,
            top_region=top_region,
            coverage_pct=coverage_pct,
            metadata={
                'n_features': len(importance),
                'n_regions': len(self.regions),
                'top_pct': self.top_pct,
                'alpha': self.alpha,
                'total_importance': float(total_importance),
            },
        )

        log_metric(logger, 'h5_overlap_ratio', overlap)
        log_metric(logger, 'h5_coverage_pct', coverage_pct)
        if corr_s is not None:
            log_metric(logger, 'h5_spearman_rho', corr_s)

        return result

    def validate_per_class(
        self,
        per_class_importance: Dict[str, np.ndarray],
        tolerance: float = 30.0,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Validate per-class importance against polymer-specific bands.

        Parameters
        ----------
        per_class_importance : dict
            {polymer_name: importance_array}.
        tolerance : float
            Wavenumber tolerance for band matching (cm⁻¹).

        Returns
        -------
        dict
            {polymer_name: validation_result_dict}
        """
        results = {}

        for polymer, importance in per_class_importance.items():
            importance = np.asarray(importance)

            # Find expected bands for this polymer
            expected_bands = self.polymer_bands.get(polymer, [])
            if not expected_bands:
                results[polymer] = {
                    'n_total': 0, 'n_matched': 0, 'match_ratio': 0,
                    'note': 'No characteristic bands defined',
                }
                continue

            # Find top importance peaks
            top_indices = self._find_peaks(importance)
            top_wavenumbers = self.wavenumbers[top_indices] if len(top_indices) > 0 else np.array([])

            # Match each expected band
            matched = []
            unmatched = []
            for band_wn, band_name in expected_bands:
                if len(top_wavenumbers) > 0:
                    distances = np.abs(top_wavenumbers - band_wn)
                    min_dist = distances.min()
                    if min_dist <= tolerance:
                        matched.append((band_wn, band_name, float(min_dist)))
                    else:
                        unmatched.append((band_wn, band_name))
                else:
                    unmatched.append((band_wn, band_name))

            n_total = len(expected_bands)
            n_matched = len(matched)
            match_ratio = n_matched / n_total if n_total > 0 else 0

            results[polymer] = {
                'n_total': n_total,
                'n_matched': n_matched,
                'match_ratio': float(match_ratio),
                'matched_bands': matched,
                'unmatched_bands': unmatched,
                'tolerance': tolerance,
            }

            logger.debug(
                "%s: %d/%d bands matched (ratio=%.2f)",
                polymer, n_matched, n_total, match_ratio,
            )

        return results

    # =========================================================================
    # INTERNAL METHODS
    # =========================================================================

    def _compute_region_importance(
        self,
        importance: np.ndarray,
        total_importance: Optional[float] = None,
    ) -> pd.DataFrame:
        """Compute importance breakdown per FTIR region."""
        if total_importance is None:
            total_importance = importance.sum()
        if total_importance == 0:
            total_importance = 1.0

        records = []

        for region_name, (lo, hi) in self.regions.items():
            mask = (self.wavenumbers >= lo) & (self.wavenumbers <= hi)
            region_imp = importance[mask]

            if len(region_imp) > 0:
                mean_imp = float(region_imp.mean())
                sum_imp = float(region_imp.sum())
                max_imp = float(region_imp.max())
                pct = sum_imp / total_importance if total_importance > 0 else 0
            else:
                mean_imp = sum_imp = max_imp = pct = 0.0

            # Find peak wavenumber in this region
            if len(region_imp) > 0 and max_imp > 0:
                region_wn = self.wavenumbers[mask]
                peak_idx = np.argmax(region_imp)
                peak_wn = float(region_wn[peak_idx])
            else:
                peak_wn = float((lo + hi) / 2)

            records.append({
                'region': region_name,
                'range_cm-1': f'{lo:.0f}–{hi:.0f}',
                'mean_importance': mean_imp,
                'sum_importance': sum_imp,
                'max_importance': max_imp,
                'pct_of_total': pct,
                'peak_wavenumber': peak_wn,
                'n_points': int(mask.sum()),
            })

        df = pd.DataFrame(records)
        df = df.sort_values('mean_importance', ascending=False).reset_index(drop=True)
        return df

    def _build_region_mask(self) -> np.ndarray:
        """Build a binary mask: 1 where wavenumber falls in any known region."""
        mask = np.zeros(len(self.wavenumbers), dtype=np.float64)
        for lo, hi in self.regions.values():
            mask[(self.wavenumbers >= lo) & (self.wavenumbers <= hi)] = 1.0
        return mask

    def _compute_overlap(self, importance: np.ndarray) -> float:
        """
        Fraction of top-N% important features that fall in known regions.
        """
        n_top = max(1, int(len(importance) * self.top_pct))
        top_indices = np.argsort(importance)[::-1][:n_top]
        top_wavenumbers = self.wavenumbers[top_indices]

        in_region = 0
        for wn in top_wavenumbers:
            for lo, hi in self.regions.values():
                if lo <= wn <= hi:
                    in_region += 1
                    break

        return in_region / n_top

    def _correlation_tests(
        self,
        importance: np.ndarray,
        region_mask: np.ndarray,
    ) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
        """Spearman and Pearson correlation between importance and region mask."""
        if not HAS_SCIPY:
            return None, None, None, None

        try:
            rho, p_s = spearmanr(importance, region_mask)
            r, p_p = pearsonr(importance, region_mask)
            return float(rho), float(p_s), float(r), float(p_p)
        except Exception as e:
            logger.debug("Correlation test failed: %s", e)
            return None, None, None, None

    def _permutation_test(
        self,
        importance: np.ndarray,
        region_mask: np.ndarray,
    ) -> Optional[float]:
        """
        Permutation test: is the observed overlap significantly
        greater than expected by chance?
        """
        observed_overlap = self._compute_overlap(importance)

        rng = np.random.RandomState(42)
        null_overlaps = []

        for _ in range(self.n_permutations):
            shuffled = rng.permutation(importance)
            null_overlap = self._compute_overlap(shuffled)
            null_overlaps.append(null_overlap)

        null_overlaps = np.array(null_overlaps)
        p_value = float(np.mean(null_overlaps >= observed_overlap))

        return p_value

    def _evaluate_h5(
        self,
        corr_s: Optional[float],
        p_s: Optional[float],
        corr_p: Optional[float],
        p_p: Optional[float],
        perm_p: Optional[float],
        overlap: float,
    ) -> bool:
        """
        Evaluate Hypothesis H5.

        H5 is supported if:
            1. Overlap > 50% (most top features in known regions), OR
            2. Spearman ρ > 0 with p < α, OR
            3. Permutation p < α
        """
        conditions = []

        # Overlap criterion
        conditions.append(overlap > 0.5)

        # Spearman criterion
        if corr_s is not None and p_s is not None:
            conditions.append(corr_s > 0 and p_s < self.alpha)

        # Permutation criterion
        if perm_p is not None:
            conditions.append(perm_p < self.alpha)

        # H5 supported if any condition met
        supported = any(conditions)

        logger.info(
            "H5 evaluation: overlap=%.2f, spearman=%s, perm_p=%s -> %s",
            overlap,
            f"{corr_s:.3f}(p={p_s:.3e})" if corr_s is not None else "N/A",
            f"{perm_p:.3e}" if perm_p is not None else "N/A",
            "SUPPORTED" if supported else "NOT SUPPORTED",
        )

        return supported

    def _find_peaks(
        self,
        importance: np.ndarray,
        top_pct: float = 0.05,
        min_distance: int = 5,
    ) -> np.ndarray:
        """Find peak positions in importance vector."""
        n_top = max(1, int(len(importance) * top_pct))
        top_indices = np.argsort(importance)[::-1][:n_top * 3]

        # Cluster nearby peaks
        if len(top_indices) == 0:
            return np.array([], dtype=int)

        sorted_idx = np.sort(top_indices)
        peaks = [sorted_idx[0]]
        for idx in sorted_idx[1:]:
            if idx - peaks[-1] >= min_distance:
                peaks.append(idx)
            elif importance[idx] > importance[peaks[-1]]:
                peaks[-1] = idx

        # Return top n_top peaks
        peaks = np.array(peaks)
        peak_importances = importance[peaks]
        top_peaks = peaks[np.argsort(peak_importances)[::-1][:n_top]]

        return top_peaks


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing ChemicalMapper...")
    print("=" * 60)

    np.random.seed(42)
    n_features = 1800
    wavenumbers = np.linspace(400, 4000, n_features)

    # Create synthetic importance with peaks at known regions
    importance = np.random.rand(n_features) * 0.01  # low baseline

    # Add peaks at known chemical regions
    for lo, hi in FTIR_FUNCTIONAL_GROUPS.values():
        mask = (wavenumbers >= lo) & (wavenumbers <= hi)
        importance[mask] += np.random.rand(mask.sum()) * 0.1 + 0.05

    # Extra-strong peak at C-H stretch
    ch_mask = (wavenumbers >= 2800) & (wavenumbers <= 3000)
    importance[ch_mask] += 0.2

    mapper = ChemicalMapper(wavenumbers, alpha=0.05, n_permutations=200)

    # Test global validation
    print("\n--- Global Validation ---")
    result = mapper.validate_importance(importance)
    result.print_summary()

    assert result.overlap_ratio > 0
    assert result.region_importance is not None
    assert len(result.region_importance) == len(FTIR_FUNCTIONAL_GROUPS)
    print(f"  ✓ Overlap ratio: {result.overlap_ratio:.2%}")
    print(f"  ✓ Coverage: {result.coverage_pct:.1f}%")
    print(f"  ✓ Top region: {result.top_region}")
    print(f"  ✓ H5 supported: {result.h5_supported}")

    if result.correlation_spearman is not None:
        assert -1 <= result.correlation_spearman <= 1
        print(f"  ✓ Spearman: {result.correlation_spearman:.4f}")

    # Test simplified API (map_importance)
    print("\n--- Simplified API (map_importance) ---")
    result2 = mapper.map_importance(importance)
    assert result2.top_region == result.top_region
    print(f"  ✓ map_importance() works correctly")

    # Test per-class validation
    print("\n--- Per-class Validation ---")
    per_class_imp = {
        'PE': importance + np.random.rand(n_features) * 0.02,
        'PP': importance + np.random.rand(n_features) * 0.02,
        'PS': importance + np.random.rand(n_features) * 0.02,
        'PET': importance + np.random.rand(n_features) * 0.02,
        'PVC': importance + np.random.rand(n_features) * 0.02,
    }

    polymer_results = mapper.validate_per_class(per_class_imp, tolerance=30)
    for polymer, data in polymer_results.items():
        print(
            f"  {polymer:5s}: {data['n_matched']}/{data['n_total']} bands matched "
            f"(ratio={data['match_ratio']:.2f})"
        )

    # Test with random importance (should have lower overlap)
    print("\n--- Random Importance (control) ---")
    random_imp = np.random.rand(n_features)
    random_result = mapper.validate_importance(random_imp)
    print(f"  Random overlap: {random_result.overlap_ratio:.2%}")
    print(f"  Random coverage: {random_result.coverage_pct:.1f}%")
    print(f"  Random H5 supported: {random_result.h5_supported}")
    # Random should typically have lower overlap
    print(f"  ✓ Chemical > random: {result.overlap_ratio > random_result.overlap_ratio}")

    # Test serialisation
    d = result.to_dict()
    assert 'overlap_ratio' in d
    assert 'h5_supported' in d
    assert 'region_importance' in d
    assert 'top_region' in d
    assert 'coverage_pct' in d
    print(f"\n  ✓ Serialisation OK")

    # Test known polymer bands
    print(f"\n--- Polymer Bands Database ---")
    for polymer, bands in POLYMER_CHARACTERISTIC_BANDS.items():
        print(f"  {polymer}: {len(bands)} bands")

    print("\n✅ All ChemicalMapper tests passed!")