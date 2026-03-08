#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Statistical Tests for Model Comparison
========================================

Provides rigorous statistical tools for comparing model performance:
    - Bootstrapped confidence intervals
    - Wilcoxon signed-rank test (paired)
    - McNemar's test (paired predictions)
    - Cohen's d effect size
    - Benjamini-Hochberg multiple comparison correction
    - Comprehensive model comparator

These tools support Hypotheses H1 (stratified vs LODO gap) and
H2 (preprocessing vs model architecture impact).

Usage:
------
    >>> from microplastic_ftir.evaluation.statistical_tests import (
    ...     StatisticalComparator, bootstrap_confidence_interval,
    ... )
    >>>
    >>> ci = bootstrap_confidence_interval(scores, confidence=0.95)
    >>>
    >>> comparator = StatisticalComparator()
    >>> result = comparator.compare_models(results_dict)
"""

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from microplastic_ftir.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Optional
try:
    from scipy.stats import wilcoxon, chi2
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class BootstrapCI:
    """Bootstrap confidence interval result."""
    mean: float
    ci_lower: float
    ci_upper: float
    std: float
    n_bootstrap: int
    confidence_level: float
    raw_scores: Optional[np.ndarray] = None

    def __repr__(self):
        return (
            f"BootstrapCI(mean={self.mean:.6f}, "
            f"CI=[{self.ci_lower:.6f}, {self.ci_upper:.6f}], "
            f"std={self.std:.6f})"
        )


@dataclass
class PairwiseComparison:
    """Result of a pairwise statistical comparison."""
    model_a: str
    model_b: str
    mean_diff: float
    p_value: float
    p_value_corrected: float
    effect_size: float   # Cohen's d
    significant: bool
    test_name: str
    direction: str       # 'A>B', 'B>A', or 'equal'


@dataclass
class ComparisonResult:
    """
    Full result of multi-model statistical comparison.

    Attributes
    ----------
    rankings : pd.DataFrame
        Models ranked by mean score with CIs.
    pairwise_p_values : pd.DataFrame
        Matrix of corrected p-values.
    pairwise_effect_sizes : pd.DataFrame
        Matrix of Cohen's d values.
    pairwise_comparisons : list of PairwiseComparison
        All pairwise test results.
    best_model : str
        Name of the best-performing model.
    significance_summary : str
        Human-readable summary.
    metadata : dict
    """
    rankings: pd.DataFrame
    pairwise_p_values: pd.DataFrame
    pairwise_effect_sizes: pd.DataFrame
    pairwise_comparisons: List[PairwiseComparison]
    best_model: str
    significance_summary: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def print_summary(self):
        """Print formatted summary."""
        print(f"\n{'='*70}")
        print("STATISTICAL COMPARISON")
        print(f"{'='*70}")
        print(f"\nBest model: {self.best_model}")
        print(f"\nRankings:")
        print(self.rankings.to_string(index=False))
        if self.significance_summary:
            print(f"\n{self.significance_summary}")
        print(f"{'='*70}\n")

    def to_dict(self) -> Dict[str, Any]:
        return {
            'best_model': self.best_model,
            'rankings': self.rankings.to_dict(orient='records'),
            'significance_summary': self.significance_summary,
            'metadata': self.metadata,
        }


# =============================================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# =============================================================================

def bootstrap_confidence_interval(
    scores: np.ndarray,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
    statistic: str = 'mean',
) -> BootstrapCI:
    """
    Compute a bootstrapped confidence interval.

    Parameters
    ----------
    scores : np.ndarray
        1-D array of metric values (e.g. per-fold F1 scores).
    confidence : float
        Confidence level (e.g. 0.95 for 95% CI).
    n_bootstrap : int
        Number of bootstrap resamples.
    seed : int
        Random seed.
    statistic : str
        'mean' or 'median'.

    Returns
    -------
    BootstrapCI
    """
    scores = np.asarray(scores, dtype=np.float64)
    rng = np.random.RandomState(seed)

    stat_fn = np.mean if statistic == 'mean' else np.median

    boot_stats = np.array([
        stat_fn(rng.choice(scores, size=len(scores), replace=True))
        for _ in range(n_bootstrap)
    ])

    alpha = 1 - confidence
    ci_lower = float(np.percentile(boot_stats, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))

    return BootstrapCI(
        mean=float(stat_fn(scores)),
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        std=float(np.std(scores)),
        n_bootstrap=n_bootstrap,
        confidence_level=confidence,
        raw_scores=scores,
    )


# =============================================================================
# EFFECT SIZE
# =============================================================================

def cohens_d(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> float:
    """
    Compute Cohen's d effect size between two score distributions.

    Interpretation:
        |d| < 0.2: negligible
        0.2 ≤ |d| < 0.5: small
        0.5 ≤ |d| < 0.8: medium
        |d| ≥ 0.8: large

    Parameters
    ----------
    scores_a, scores_b : np.ndarray
        Score arrays (same length preferred for paired data).

    Returns
    -------
    float
        Cohen's d.  Positive means A > B.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)

    mean_diff = a.mean() - b.mean()
    pooled_std = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)

    if pooled_std < 1e-12:
        return 0.0

    return float(mean_diff / pooled_std)


def interpret_cohens_d(d: float) -> str:
    """Return human-readable interpretation of Cohen's d."""
    d_abs = abs(d)
    if d_abs < 0.2:
        return "negligible"
    elif d_abs < 0.5:
        return "small"
    elif d_abs < 0.8:
        return "medium"
    else:
        return "large"


# =============================================================================
# HYPOTHESIS TESTS
# =============================================================================

def wilcoxon_signed_rank(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    alternative: str = 'two-sided',
) -> Tuple[float, float]:
    """
    Wilcoxon signed-rank test for paired samples.

    Non-parametric alternative to paired t-test.  Appropriate for
    comparing two models across the same CV folds.

    Parameters
    ----------
    scores_a, scores_b : np.ndarray
        Paired score arrays (same length).
    alternative : str
        'two-sided', 'greater', or 'less'.

    Returns
    -------
    (statistic, p_value)
    """
    if not HAS_SCIPY:
        raise ImportError("scipy is required for Wilcoxon test")

    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)

    diff = a - b

    # Wilcoxon requires non-zero differences
    non_zero = diff[diff != 0]
    if len(non_zero) < 3:
        return 0.0, 1.0

    try:
        stat, p_val = wilcoxon(a, b, alternative=alternative)
        return float(stat), float(p_val)
    except Exception:
        return 0.0, 1.0


def mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> Tuple[float, float]:
    """
    McNemar's test for comparing two classifiers on the same data.

    Tests whether the two models make the same types of errors.

    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_pred_a, y_pred_b : np.ndarray
        Predictions from model A and model B.

    Returns
    -------
    (statistic, p_value)
    """
    if not HAS_SCIPY:
        raise ImportError("scipy is required for McNemar's test")

    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)

    # Contingency table
    # b = A correct & B wrong
    # c = A wrong & B correct
    b = np.sum(correct_a & ~correct_b)
    c = np.sum(~correct_a & correct_b)

    if b + c == 0:
        return 0.0, 1.0

    # McNemar's chi-squared (with continuity correction)
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p_val = 1 - chi2.cdf(stat, df=1)

    return float(stat), float(p_val)


# =============================================================================
# MULTIPLE COMPARISON CORRECTION
# =============================================================================

def benjamini_hochberg(
    p_values: np.ndarray,
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Benjamini-Hochberg procedure for controlling False Discovery Rate.

    Parameters
    ----------
    p_values : np.ndarray
        1-D array of raw p-values.
    alpha : float
        Significance level.

    Returns
    -------
    (corrected_p_values, reject_mask)
        corrected_p_values: adjusted p-values
        reject_mask: boolean array, True where null hypothesis is rejected
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)

    if m == 0:
        return np.array([]), np.array([], dtype=bool)

    # Sort p-values
    sorted_idx = np.argsort(p)
    sorted_p = p[sorted_idx]

    # Compute corrected p-values
    corrected = np.empty(m)
    for i, idx in enumerate(sorted_idx):
        rank = i + 1
        corrected[idx] = sorted_p[i] * m / rank

    # Enforce monotonicity (from largest to smallest)
    sorted_corrected_idx = np.argsort(p)[::-1]
    for i in range(1, m):
        curr = sorted_corrected_idx[i]
        prev = sorted_corrected_idx[i - 1]
        corrected[curr] = min(corrected[curr], corrected[prev])

    # Clip to [0, 1]
    corrected = np.clip(corrected, 0.0, 1.0)

    # Reject mask
    reject = corrected < alpha

    return corrected, reject


# =============================================================================
# MODEL COMPARATOR
# =============================================================================

class StatisticalComparator:
    """
    Comprehensive statistical comparison of multiple models.

    Parameters
    ----------
    alpha : float
        Significance level.
    n_bootstrap : int
        Bootstrap resamples for CIs.
    confidence_level : float
        CI confidence level.
    test : str
        'wilcoxon' or 'mcnemar'.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
        test: str = 'wilcoxon',
    ):
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        self.confidence_level = confidence_level
        self.test = test

    def compare_models(
        self,
        model_scores: Dict[str, np.ndarray],
    ) -> ComparisonResult:
        """
        Compare multiple models using their per-fold scores.

        Parameters
        ----------
        model_scores : dict
            {model_name: np.ndarray of per-fold scores}.
            All arrays should have the same length (same folds).

        Returns
        -------
        ComparisonResult
        """
        model_names = sorted(model_scores.keys())
        n_models = len(model_names)

        if n_models < 2:
            raise ValueError("Need at least 2 models to compare")

        # ----- Rankings with CIs -----------------------------------------
        ranking_records = []
        cis = {}

        for name in model_names:
            scores = np.asarray(model_scores[name])
            ci = bootstrap_confidence_interval(
                scores,
                confidence=self.confidence_level,
                n_bootstrap=self.n_bootstrap,
            )
            cis[name] = ci
            ranking_records.append({
                'model': name,
                'mean': ci.mean,
                'std': ci.std,
                'ci_lower': ci.ci_lower,
                'ci_upper': ci.ci_upper,
                'n_scores': len(scores),
            })

        rankings_df = pd.DataFrame(ranking_records)
        rankings_df = rankings_df.sort_values('mean', ascending=False).reset_index(drop=True)
        rankings_df.insert(0, 'rank', range(1, len(rankings_df) + 1))

        best_model = rankings_df.iloc[0]['model']

        # ----- Pairwise comparisons --------------------------------------
        p_matrix = np.ones((n_models, n_models))
        d_matrix = np.zeros((n_models, n_models))
        pairwise_list: List[PairwiseComparison] = []

        raw_p_values = []
        pair_indices = []

        for i in range(n_models):
            for j in range(i + 1, n_models):
                a_scores = np.asarray(model_scores[model_names[i]])
                b_scores = np.asarray(model_scores[model_names[j]])

                # Effect size
                d = cohens_d(a_scores, b_scores)
                d_matrix[i, j] = d
                d_matrix[j, i] = -d

                # Statistical test
                if len(a_scores) == len(b_scores) and len(a_scores) >= 3:
                    if self.test == 'wilcoxon' and HAS_SCIPY:
                        _, p_val = wilcoxon_signed_rank(a_scores, b_scores)
                    else:
                        p_val = 1.0
                else:
                    p_val = 1.0

                raw_p_values.append(p_val)
                pair_indices.append((i, j))

        # BH correction
        if raw_p_values:
            corrected_p, reject = benjamini_hochberg(
                np.array(raw_p_values), self.alpha,
            )

            for idx, (i, j) in enumerate(pair_indices):
                p_matrix[i, j] = corrected_p[idx]
                p_matrix[j, i] = corrected_p[idx]

                mean_diff = float(
                    np.mean(model_scores[model_names[i]]) -
                    np.mean(model_scores[model_names[j]])
                )

                direction = 'equal'
                if reject[idx]:
                    direction = 'A>B' if mean_diff > 0 else 'B>A'

                pairwise_list.append(PairwiseComparison(
                    model_a=model_names[i],
                    model_b=model_names[j],
                    mean_diff=mean_diff,
                    p_value=raw_p_values[idx],
                    p_value_corrected=corrected_p[idx],
                    effect_size=d_matrix[i, j],
                    significant=bool(reject[idx]),
                    test_name=self.test,
                    direction=direction,
                ))

        p_df = pd.DataFrame(p_matrix, index=model_names, columns=model_names)
        d_df = pd.DataFrame(d_matrix, index=model_names, columns=model_names)

        # ----- Summary ---------------------------------------------------
        sig_pairs = [p for p in pairwise_list if p.significant]
        summary_parts = [
            f"Compared {n_models} models using {self.test} test "
            f"with BH correction (α={self.alpha}).",
            f"{len(sig_pairs)}/{len(pairwise_list)} pairwise comparisons "
            f"are statistically significant.",
        ]

        if sig_pairs:
            summary_parts.append("\nSignificant differences:")
            for p in sig_pairs:
                d_interp = interpret_cohens_d(p.effect_size)
                summary_parts.append(
                    f"  {p.model_a} vs {p.model_b}: "
                    f"p={p.p_value_corrected:.4f}, d={p.effect_size:.3f} ({d_interp}), "
                    f"direction={p.direction}"
                )

        logger.info(
            "Comparison: %d models, %d/%d significant pairs",
            n_models, len(sig_pairs), len(pairwise_list),
        )

        return ComparisonResult(
            rankings=rankings_df,
            pairwise_p_values=p_df,
            pairwise_effect_sizes=d_df,
            pairwise_comparisons=pairwise_list,
            best_model=best_model,
            significance_summary='\n'.join(summary_parts),
            metadata={
                'alpha': self.alpha,
                'test': self.test,
                'n_bootstrap': self.n_bootstrap,
                'confidence_level': self.confidence_level,
            },
        )

    def compare_preprocessing_vs_model(
        self,
        preprocessing_scores: Dict[str, np.ndarray],
        model_scores: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        """
        Compare impact of preprocessing vs model architecture.

        Supports Hypothesis H2: preprocessing impact >= model impact.

        Parameters
        ----------
        preprocessing_scores : dict
            {pipeline_name: per-fold scores} (same model, different preprocessing).
        model_scores : dict
            {model_name: per-fold scores} (same preprocessing, different models).

        Returns
        -------
        dict
            Analysis with variance decomposition and conclusion.
        """
        # Compute variance across preprocessing pipelines
        pp_means = [np.mean(s) for s in preprocessing_scores.values()]
        pp_variance = np.var(pp_means) if pp_means else 0

        # Compute variance across models
        model_means = [np.mean(s) for s in model_scores.values()]
        model_variance = np.var(model_means) if model_means else 0

        # Range (max - min)
        pp_range = max(pp_means) - min(pp_means) if pp_means else 0
        model_range = max(model_means) - min(model_means) if model_means else 0

        # Determine which has more impact
        if pp_variance > 0 or model_variance > 0:
            total_var = pp_variance + model_variance
            pp_pct = pp_variance / total_var * 100 if total_var > 0 else 50
            model_pct = model_variance / total_var * 100 if total_var > 0 else 50
        else:
            pp_pct = 50
            model_pct = 50

        h2_supported = pp_pct >= model_pct

        result = {
            'preprocessing_variance': float(pp_variance),
            'model_variance': float(model_variance),
            'preprocessing_range': float(pp_range),
            'model_range': float(model_range),
            'preprocessing_impact_pct': float(pp_pct),
            'model_impact_pct': float(model_pct),
            'h2_supported': h2_supported,
            'conclusion': (
                f"Preprocessing accounts for {pp_pct:.1f}% of performance variance, "
                f"model architecture for {model_pct:.1f}%. "
                f"H2 {'SUPPORTED' if h2_supported else 'NOT SUPPORTED'}: "
                f"preprocessing impact {'≥' if h2_supported else '<'} model impact."
            ),
        }

        logger.info("H2 analysis: %s", result['conclusion'])
        return result


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing statistical_tests...")
    print("=" * 60)

    np.random.seed(42)

    # Test bootstrap CI
    print("\n--- Bootstrap CI ---")
    scores = np.array([0.90, 0.91, 0.89, 0.92, 0.88])
    ci = bootstrap_confidence_interval(scores, confidence=0.95)
    print(f"  {ci}")
    assert ci.ci_lower < ci.mean < ci.ci_upper
    print(f"  ✓ CI bounds correct")

    # Test Cohen's d
    print("\n--- Cohen's d ---")
    a = np.array([0.90, 0.91, 0.89, 0.92, 0.88])
    b = np.array([0.80, 0.81, 0.79, 0.82, 0.78])
    d = cohens_d(a, b)
    interp = interpret_cohens_d(d)
    print(f"  d = {d:.4f} ({interp})")
    assert d > 0
    assert interp == 'large'
    print(f"  ✓ Large effect detected")

    # Test Wilcoxon
    if HAS_SCIPY:
        print("\n--- Wilcoxon ---")
        stat, p = wilcoxon_signed_rank(a, b)
        print(f"  stat={stat:.4f}, p={p:.6f}")
        assert p < 0.05
        print(f"  ✓ Significant difference detected")

        # Test McNemar
        print("\n--- McNemar ---")
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 10)
        y_pred_a = y_true.copy()
        y_pred_b = y_true.copy()
        y_pred_a[:20] = 1 - y_pred_a[:20]  # A wrong on first 20
        y_pred_b[30:50] = 1 - y_pred_b[30:50]  # B wrong on 30-50

        stat, p = mcnemar_test(y_true, y_pred_a, y_pred_b)
        print(f"  stat={stat:.4f}, p={p:.6f}")
        print(f"  ✓ McNemar computed")

    # Test BH correction
    print("\n--- Benjamini-Hochberg ---")
    p_vals = np.array([0.001, 0.01, 0.04, 0.05, 0.10, 0.50])
    corrected, reject = benjamini_hochberg(p_vals, alpha=0.05)
    print(f"  Raw:       {p_vals}")
    print(f"  Corrected: {np.round(corrected, 4)}")
    print(f"  Reject:    {reject}")
    assert reject[0]  # smallest should be rejected
    print(f"  ✓ BH correction applied")

    # Test comparator
    print("\n--- Model Comparator ---")
    model_scores = {
        'RF':     np.array([0.90, 0.91, 0.89, 0.92, 0.88]),
        'SVM':    np.array([0.85, 0.86, 0.84, 0.87, 0.83]),
        'XGB':    np.array([0.91, 0.92, 0.90, 0.93, 0.89]),
        'SE-CNN': np.array([0.93, 0.94, 0.92, 0.95, 0.91]),
    }

    comparator = StatisticalComparator(alpha=0.05)
    result = comparator.compare_models(model_scores)
    result.print_summary()

    assert result.best_model == 'SE-CNN'
    assert len(result.pairwise_comparisons) > 0
    print(f"  ✓ Best model: {result.best_model}")

    # Test H2 analysis
    print("\n--- H2: Preprocessing vs Model ---")
    pp_scores = {
        'raw':         np.array([0.80, 0.81, 0.79, 0.82, 0.78]),
        'als+snv':     np.array([0.90, 0.91, 0.89, 0.92, 0.88]),
        'als+d1+snv':  np.array([0.88, 0.89, 0.87, 0.90, 0.86]),
    }
    m_scores = {
        'RF':  np.array([0.89, 0.90, 0.88, 0.91, 0.87]),
        'SVM': np.array([0.88, 0.89, 0.87, 0.90, 0.86]),
        'XGB': np.array([0.90, 0.91, 0.89, 0.92, 0.88]),
    }

    h2 = comparator.compare_preprocessing_vs_model(pp_scores, m_scores)
    print(f"  {h2['conclusion']}")
    print(f"  ✓ H2 analysis complete")

    # Test serialisation
    d = result.to_dict()
    assert 'best_model' in d
    print(f"\n  ✓ Serialisation OK")

    print("\n✅ All statistical_tests tests passed!")