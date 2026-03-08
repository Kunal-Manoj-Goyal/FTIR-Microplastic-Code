#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Failure Taxonomy and Error Analysis
=====================================

Systematically analyses model errors to identify patterns and
actionable insights:

1. **Confusion Pair Analysis**: which polymer pairs are most confused
   and why (spectral similarity, overlapping bands).

2. **Error Source Attribution**: do errors correlate with dataset source,
   weathering status, or spectral quality?

3. **Spectral Error Signatures**: average spectra of misclassified
   samples vs correctly classified, to identify systematic artefacts.

4. **Confidence Analysis**: are misclassified samples low-confidence
   or high-confidence (i.e., confident mistakes)?

Usage:
------
    >>> from microplastic_ftir.failure_analysis.taxonomy import FailureAnalyser
    >>>
    >>> analyser = FailureAnalyser(wavenumbers, class_names)
    >>> result = analyser.analyse(y_true, y_pred, X, sources, weathering, y_proba)
"""

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from microplastic_ftir.utils.logging_utils import get_logger

logger = get_logger(__name__)


# =============================================================================
# RESULT DATACLASS
# =============================================================================

@dataclass
class ConfusionPair:
    """A frequently confused class pair."""
    true_class: str
    predicted_class: str
    count: int
    pct_of_true: float
    pct_of_errors: float
    mean_confidence: float
    spectral_similarity: Optional[float] = None


@dataclass
class FailureAnalysisResult:
    """
    Complete failure analysis result.

    Attributes
    ----------
    n_total : int
    n_correct : int
    n_errors : int
    error_rate : float
    top_confusion_pairs : list of ConfusionPair
    error_by_source : dict
    error_by_weathering : dict
    confidence_analysis : dict
    spectral_signatures : dict
    per_class_error_rate : pd.DataFrame
    actionable_insights : list of str
    metadata : dict
    """
    n_total: int = 0
    n_correct: int = 0
    n_errors: int = 0
    error_rate: float = 0.0
    top_confusion_pairs: List[ConfusionPair] = field(default_factory=list)
    error_by_source: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    error_by_weathering: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    confidence_analysis: Dict[str, Any] = field(default_factory=dict)
    spectral_signatures: Dict[str, np.ndarray] = field(default_factory=dict)
    per_class_error_rate: Optional[pd.DataFrame] = None
    actionable_insights: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def print_summary(self, top_n: int = 10):
        """Print formatted summary."""
        print(f"\n{'='*70}")
        print("FAILURE ANALYSIS")
        print(f"{'='*70}")
        print(f"  Total:   {self.n_total}")
        print(f"  Correct: {self.n_correct} ({1 - self.error_rate:.1%})")
        print(f"  Errors:  {self.n_errors} ({self.error_rate:.1%})")

        # Top confusion pairs
        if self.top_confusion_pairs:
            print(f"\n  Top-{top_n} Confused Pairs:")
            print(f"  {'─'*60}")
            print(f"  {'True':>15s} → {'Predicted':<15s} | {'Count':>5s} | {'%True':>6s} | {'%Err':>6s} | {'Conf':>5s}")
            print(f"  {'─'*60}")
            for pair in self.top_confusion_pairs[:top_n]:
                print(
                    f"  {pair.true_class:>15s} → {pair.predicted_class:<15s} | "
                    f"{pair.count:5d} | {pair.pct_of_true:5.1f}% | "
                    f"{pair.pct_of_errors:5.1f}% | {pair.mean_confidence:.3f}"
                )

        # Per-class error rates
        if self.per_class_error_rate is not None:
            print(f"\n  Per-class Error Rates:")
            print(self.per_class_error_rate.to_string(index=True))

        # Error by source
        if self.error_by_source:
            print(f"\n  Error Rate by Source:")
            for source, data in sorted(self.error_by_source.items()):
                print(f"    {source:15s}: {data['error_rate']:.1%} ({data['n_errors']}/{data['n_total']})")

        # Error by weathering
        if self.error_by_weathering:
            print(f"\n  Error Rate by Weathering:")
            for status, data in sorted(self.error_by_weathering.items()):
                print(f"    {status:15s}: {data['error_rate']:.1%} ({data['n_errors']}/{data['n_total']})")

        # Confidence analysis
        if self.confidence_analysis:
            ca = self.confidence_analysis
            print(f"\n  Confidence Analysis:")
            print(f"    Correct mean confidence:   {ca.get('correct_mean_conf', 0):.4f}")
            print(f"    Incorrect mean confidence: {ca.get('incorrect_mean_conf', 0):.4f}")
            print(f"    High-conf errors (>0.9):   {ca.get('high_conf_errors', 0)}")
            print(f"    Low-conf correct (<0.5):   {ca.get('low_conf_correct', 0)}")

        # Insights
        if self.actionable_insights:
            print(f"\n  Actionable Insights:")
            for i, insight in enumerate(self.actionable_insights, 1):
                print(f"    {i}. {insight}")

        print(f"{'='*70}\n")

    def to_dict(self) -> Dict[str, Any]:
        d = {
            'n_total': self.n_total,
            'n_correct': self.n_correct,
            'n_errors': self.n_errors,
            'error_rate': float(self.error_rate),
            'top_confusion_pairs': [
                {
                    'true': p.true_class, 'predicted': p.predicted_class,
                    'count': p.count, 'pct_of_true': p.pct_of_true,
                    'pct_of_errors': p.pct_of_errors,
                }
                for p in self.top_confusion_pairs
            ],
            'error_by_source': self.error_by_source,
            'error_by_weathering': self.error_by_weathering,
            'confidence_analysis': {
                k: v for k, v in self.confidence_analysis.items()
                if not isinstance(v, np.ndarray)
            },
            'actionable_insights': self.actionable_insights,
        }
        return d


# =============================================================================
# FAILURE ANALYSER
# =============================================================================

class FailureAnalyser:
    """
    Systematic failure analysis for classification models.

    Parameters
    ----------
    wavenumbers : np.ndarray, optional
        Wavenumber grid for spectral analysis.
    class_names : list of str, optional
        Ordered class names.
    top_n_pairs : int
        Number of top confusion pairs to report.
    """

    def __init__(
        self,
        wavenumbers: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None,
        top_n_pairs: int = 15,
    ):
        self.wavenumbers = wavenumbers
        self.class_names = class_names
        self.top_n_pairs = top_n_pairs

    def analyse(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        X: Optional[np.ndarray] = None,
        sources: Optional[np.ndarray] = None,
        weathering: Optional[np.ndarray] = None,
        y_proba: Optional[np.ndarray] = None,
    ) -> FailureAnalysisResult:
        """
        Run full failure analysis.

        Parameters
        ----------
        y_true, y_pred : np.ndarray
            True and predicted labels (integer-encoded).
        X : np.ndarray, optional
            Spectral data for spectral signature analysis.
        sources : np.ndarray, optional
            Dataset source per sample.
        weathering : np.ndarray, optional
            Weathering status per sample.
        y_proba : np.ndarray, optional
            Predicted probabilities.

        Returns
        -------
        FailureAnalysisResult
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        correct_mask = y_true == y_pred
        n_total = len(y_true)
        n_correct = int(correct_mask.sum())
        n_errors = n_total - n_correct
        error_rate = n_errors / n_total if n_total > 0 else 0

        # Class names
        unique_labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
        if self.class_names is None:
            class_names = [str(l) for l in unique_labels]
        else:
            class_names = self.class_names
        label_to_name = {l: class_names[i] if i < len(class_names) else str(l)
                         for i, l in enumerate(unique_labels)}

        # Confusion pairs
        top_pairs = self._confusion_pairs(
            y_true, y_pred, y_proba, label_to_name, unique_labels, n_errors,
        )

        # Per-class error rate
        per_class_df = self._per_class_error_rate(
            y_true, y_pred, label_to_name, unique_labels,
        )

        # Error by source
        error_by_source = {}
        if sources is not None:
            error_by_source = self._error_by_group(
                correct_mask, sources, 'source',
            )

        # Error by weathering
        error_by_weathering = {}
        if weathering is not None:
            error_by_weathering = self._error_by_group(
                correct_mask, weathering, 'weathering',
            )

        # Confidence analysis
        confidence_analysis = {}
        if y_proba is not None:
            confidence_analysis = self._confidence_analysis(
                y_true, y_pred, y_proba, correct_mask,
            )

        # Spectral signatures
        spectral_signatures = {}
        if X is not None:
            spectral_signatures = self._spectral_signatures(
                X, correct_mask, y_true, y_pred, label_to_name,
            )

        # Actionable insights
        insights = self._generate_insights(
            top_pairs, per_class_df, error_by_source,
            error_by_weathering, confidence_analysis, error_rate,
        )

        return FailureAnalysisResult(
            n_total=n_total,
            n_correct=n_correct,
            n_errors=n_errors,
            error_rate=error_rate,
            top_confusion_pairs=top_pairs,
            error_by_source=error_by_source,
            error_by_weathering=error_by_weathering,
            confidence_analysis=confidence_analysis,
            spectral_signatures=spectral_signatures,
            per_class_error_rate=per_class_df,
            actionable_insights=insights,
            metadata={
                'has_spectra': X is not None,
                'has_sources': sources is not None,
                'has_weathering': weathering is not None,
                'has_probabilities': y_proba is not None,
            },
        )

    # =========================================================================
    # CONFUSION PAIRS
    # =========================================================================

    def _confusion_pairs(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray],
        label_to_name: Dict[int, str],
        unique_labels: List[int],
        n_errors: int,
    ) -> List[ConfusionPair]:
        """Extract top confusion pairs."""
        cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
        pairs = []

        for i, true_label in enumerate(unique_labels):
            for j, pred_label in enumerate(unique_labels):
                if i == j:
                    continue
                count = int(cm[i, j])
                if count == 0:
                    continue

                true_total = int(cm[i].sum())
                pct_of_true = count / true_total * 100 if true_total > 0 else 0
                pct_of_errors = count / n_errors * 100 if n_errors > 0 else 0

                # Mean confidence for these misclassifications
                mean_conf = 0.0
                if y_proba is not None:
                    mask = (y_true == true_label) & (y_pred == pred_label)
                    if mask.sum() > 0:
                        confidences = np.max(y_proba[mask], axis=1)
                        mean_conf = float(confidences.mean())

                pairs.append(ConfusionPair(
                    true_class=label_to_name.get(true_label, str(true_label)),
                    predicted_class=label_to_name.get(pred_label, str(pred_label)),
                    count=count,
                    pct_of_true=pct_of_true,
                    pct_of_errors=pct_of_errors,
                    mean_confidence=mean_conf,
                ))

        pairs.sort(key=lambda p: -p.count)
        return pairs[:self.top_n_pairs]

    # =========================================================================
    # PER-CLASS ERROR RATE
    # =========================================================================

    def _per_class_error_rate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        label_to_name: Dict[int, str],
        unique_labels: List[int],
    ) -> pd.DataFrame:
        """Compute per-class error rates."""
        records = []
        for label in unique_labels:
            mask = y_true == label
            total = int(mask.sum())
            if total == 0:
                continue
            correct = int((y_pred[mask] == label).sum())
            errors = total - correct
            error_rate = errors / total

            name = label_to_name.get(label, str(label))
            records.append({
                'class': name,
                'total': total,
                'correct': correct,
                'errors': errors,
                'error_rate': error_rate,
            })

        df = pd.DataFrame(records).set_index('class')
        df = df.sort_values('error_rate', ascending=False)
        return df

    # =========================================================================
    # ERROR BY GROUP
    # =========================================================================

    def _error_by_group(
        self,
        correct_mask: np.ndarray,
        groups: np.ndarray,
        group_name: str,
    ) -> Dict[str, Dict[str, Any]]:
        """Compute error rates grouped by a categorical variable."""
        result = {}
        for group in sorted(np.unique(groups)):
            mask = groups == group
            total = int(mask.sum())
            if total == 0:
                continue
            errors = int((~correct_mask[mask]).sum())
            result[str(group)] = {
                'n_total': total,
                'n_errors': errors,
                'n_correct': total - errors,
                'error_rate': errors / total,
            }
        return result

    # =========================================================================
    # CONFIDENCE ANALYSIS
    # =========================================================================

    def _confidence_analysis(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        correct_mask: np.ndarray,
    ) -> Dict[str, Any]:
        """Analyse prediction confidence vs correctness."""
        confidences = np.max(y_proba, axis=1)

        correct_conf = confidences[correct_mask]
        incorrect_conf = confidences[~correct_mask]

        result = {
            'correct_mean_conf': float(correct_conf.mean()) if len(correct_conf) > 0 else 0,
            'correct_median_conf': float(np.median(correct_conf)) if len(correct_conf) > 0 else 0,
            'incorrect_mean_conf': float(incorrect_conf.mean()) if len(incorrect_conf) > 0 else 0,
            'incorrect_median_conf': float(np.median(incorrect_conf)) if len(incorrect_conf) > 0 else 0,
            'high_conf_errors': int((incorrect_conf > 0.9).sum()) if len(incorrect_conf) > 0 else 0,
            'low_conf_correct': int((correct_conf < 0.5).sum()) if len(correct_conf) > 0 else 0,
            'conf_gap': float(
                correct_conf.mean() - incorrect_conf.mean()
            ) if len(correct_conf) > 0 and len(incorrect_conf) > 0 else 0,
        }

        # Confidence bins
        bins = np.linspace(0, 1, 11)
        for i in range(len(bins) - 1):
            lo, hi = bins[i], bins[i + 1]
            mask = (confidences >= lo) & (confidences < hi)
            if i == len(bins) - 2:
                mask = (confidences >= lo) & (confidences <= hi)
            n_bin = int(mask.sum())
            if n_bin > 0:
                bin_acc = float(correct_mask[mask].mean())
                result[f'bin_{lo:.1f}_{hi:.1f}_acc'] = bin_acc
                result[f'bin_{lo:.1f}_{hi:.1f}_count'] = n_bin

        return result

    # =========================================================================
    # SPECTRAL SIGNATURES
    # =========================================================================

    def _spectral_signatures(
        self,
        X: np.ndarray,
        correct_mask: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        label_to_name: Dict[int, str],
    ) -> Dict[str, np.ndarray]:
        """Compute average spectra for correct vs incorrect samples."""
        signatures = {}

        # Overall correct vs incorrect
        if correct_mask.sum() > 0:
            signatures['mean_correct'] = X[correct_mask].mean(axis=0)
        if (~correct_mask).sum() > 0:
            signatures['mean_incorrect'] = X[~correct_mask].mean(axis=0)

        # Difference
        if 'mean_correct' in signatures and 'mean_incorrect' in signatures:
            signatures['diff_incorrect_minus_correct'] = (
                signatures['mean_incorrect'] - signatures['mean_correct']
            )

        # Per misclassification: mean spectrum of true class vs what was predicted
        for true_label in np.unique(y_true):
            error_mask = (y_true == true_label) & (~correct_mask)
            if error_mask.sum() >= 3:
                name = label_to_name.get(true_label, str(true_label))
                signatures[f'mean_error_{name}'] = X[error_mask].mean(axis=0)

        return signatures

    # =========================================================================
    # ACTIONABLE INSIGHTS
    # =========================================================================

    def _generate_insights(
        self,
        pairs: List[ConfusionPair],
        per_class_df: pd.DataFrame,
        error_by_source: Dict,
        error_by_weathering: Dict,
        confidence: Dict,
        overall_error: float,
    ) -> List[str]:
        """Generate human-readable actionable insights."""
        insights = []

        # Top confusion pair
        if pairs:
            top = pairs[0]
            insights.append(
                f"Most confused pair: {top.true_class} → {top.predicted_class} "
                f"({top.count} errors, {top.pct_of_true:.1f}% of {top.true_class} samples). "
                f"Consider adding more discriminative features for these classes."
            )

        # High-error classes
        if per_class_df is not None and len(per_class_df) > 0:
            worst = per_class_df.iloc[0]
            if worst['error_rate'] > 0.3:
                insights.append(
                    f"Class '{worst.name}' has a high error rate ({worst['error_rate']:.0%}). "
                    f"Consider augmenting training data for this class."
                )

        # Weathering impact
        if error_by_weathering:
            rates = {k: v['error_rate'] for k, v in error_by_weathering.items()}
            if 'weathered' in rates and 'pristine' in rates:
                gap = rates['weathered'] - rates['pristine']
                if gap > 0.1:
                    insights.append(
                        f"Weathered samples have {gap:.0%} higher error rate than pristine. "
                        f"Domain adaptation (few-shot fine-tuning) is recommended."
                    )

        # Source bias
        if error_by_source and len(error_by_source) > 1:
            rates = {k: v['error_rate'] for k, v in error_by_source.items()}
            worst_source = max(rates, key=rates.get)
            best_source = min(rates, key=rates.get)
            gap = rates[worst_source] - rates[best_source]
            if gap > 0.15:
                insights.append(
                    f"Large performance gap between sources: {worst_source} "
                    f"({rates[worst_source]:.0%} errors) vs {best_source} "
                    f"({rates[best_source]:.0%}). Instrument/lab bias likely."
                )

        # Confident mistakes
        if confidence:
            high_conf_err = confidence.get('high_conf_errors', 0)
            if high_conf_err > 0:
                insights.append(
                    f"{high_conf_err} errors made with >90% confidence. "
                    f"Model is confidently wrong — check for systematic "
                    f"labelling errors or spectral artefacts."
                )

        # Good overall performance
        if overall_error < 0.05:
            insights.append(
                "Overall error rate is low (<5%). Focus on the specific "
                "failure modes above for marginal improvements."
            )

        return insights


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing FailureAnalyser...")
    print("=" * 60)

    np.random.seed(42)
    n_samples = 500
    n_classes = 5
    n_features = 100
    class_names = ['PE', 'PP', 'PS', 'PET', 'PVC']

    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred = y_true.copy()
    error_mask = np.random.rand(n_samples) < 0.15
    y_pred[error_mask] = np.random.randint(0, n_classes, error_mask.sum())

    X = np.random.randn(n_samples, n_features) * 0.1 + 0.5
    sources = np.random.choice(['SLOPP', 'FLOPP', 'Data_Gov'], n_samples)
    weathering = np.random.choice(['pristine', 'weathered'], n_samples, p=[0.7, 0.3])

    y_proba = np.random.dirichlet(np.ones(n_classes) * 2, n_samples)
    for i in range(n_samples):
        y_proba[i, y_pred[i]] += 3
    y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)

    wavenumbers = np.linspace(400, 4000, n_features)

    analyser = FailureAnalyser(
        wavenumbers=wavenumbers,
        class_names=class_names,
    )

    result = analyser.analyse(
        y_true, y_pred, X,
        sources=sources,
        weathering=weathering,
        y_proba=y_proba,
    )
    result.print_summary()

    # Verify
    assert result.n_total == n_samples
    assert result.n_correct + result.n_errors == n_samples
    assert len(result.top_confusion_pairs) > 0
    assert len(result.error_by_source) > 0
    assert len(result.error_by_weathering) > 0
    assert 'correct_mean_conf' in result.confidence_analysis
    assert len(result.spectral_signatures) > 0
    assert result.per_class_error_rate is not None
    assert len(result.actionable_insights) > 0
    print(f"✓ All fields populated")

    # Serialisation
    d = result.to_dict()
    assert 'error_rate' in d
    assert 'top_confusion_pairs' in d
    print(f"✓ Serialisation OK")

    # Test without optional data
    result_minimal = analyser.analyse(y_true, y_pred)
    assert result_minimal.n_errors > 0
    print(f"✓ Minimal analysis (no X, no meta) OK")

    print("\n✅ All FailureAnalyser tests passed!")