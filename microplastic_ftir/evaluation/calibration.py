#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Probability Calibration Analysis
==================================

Assesses whether predicted probabilities are well-calibrated — i.e.,
whether a predicted probability of 0.8 corresponds to ~80% true
positive rate.

Provides:
    - Expected Calibration Error (ECE)
    - Maximum Calibration Error (MCE)
    - Reliability diagram data (for plotting)
    - Multi-class calibration analysis
    - ``CalibrationAnalyser`` for comprehensive reports

Well-calibrated probabilities are important for:
    - Trustworthy uncertainty estimates in environmental monitoring
    - Deciding when to flag low-confidence predictions for human review
    - Fair comparison of models (poorly calibrated ≠ poorly accurate)

Usage:
------
    >>> from microplastic_ftir.evaluation.calibration import (
    ...     CalibrationAnalyser, expected_calibration_error,
    ... )
    >>>
    >>> analyser = CalibrationAnalyser()
    >>> result = analyser.analyse(y_true, y_proba, class_names)
    >>> result.print_summary()
"""

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from microplastic_ftir.utils.logging_utils import get_logger

logger = get_logger(__name__)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class ReliabilityBin:
    """Data for one bin in a reliability diagram."""
    bin_lower: float
    bin_upper: float
    bin_mid: float
    avg_confidence: float
    avg_accuracy: float
    count: int
    gap: float          # |accuracy - confidence|


@dataclass
class CalibrationResult:
    """
    Full calibration analysis result.

    Attributes
    ----------
    ece : float
        Expected Calibration Error (weighted by bin count).
    mce : float
        Maximum Calibration Error (worst bin).
    ace : float
        Average Calibration Error (unweighted).
    overconfidence_ratio : float
        Fraction of bins where confidence > accuracy.
    bins : list of ReliabilityBin
        Per-bin data for reliability diagrams.
    per_class_ece : dict
        {class_name: ECE} for each class (OvR).
    n_samples : int
    n_bins : int
    metadata : dict
    """
    ece: float = 0.0
    mce: float = 0.0
    ace: float = 0.0
    overconfidence_ratio: float = 0.0
    bins: List[ReliabilityBin] = field(default_factory=list)
    per_class_ece: Dict[str, float] = field(default_factory=dict)
    n_samples: int = 0
    n_bins: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def print_summary(self):
        """Print formatted summary."""
        print(f"\n{'='*60}")
        print("CALIBRATION ANALYSIS")
        print(f"{'='*60}")
        print(f"  Samples:              {self.n_samples}")
        print(f"  Bins:                 {self.n_bins}")
        print(f"  ECE:                  {self.ece:.6f}")
        print(f"  MCE:                  {self.mce:.6f}")
        print(f"  ACE:                  {self.ace:.6f}")
        print(f"  Overconfidence ratio: {self.overconfidence_ratio:.2%}")

        if self.bins:
            print(f"\n  {'Bin':>12s} | {'Conf':>6s} | {'Acc':>6s} | {'Gap':>6s} | {'Count':>6s}")
            print(f"  {'-'*48}")
            for b in self.bins:
                if b.count > 0:
                    print(
                        f"  [{b.bin_lower:.2f},{b.bin_upper:.2f}] | "
                        f"{b.avg_confidence:.4f} | {b.avg_accuracy:.4f} | "
                        f"{b.gap:.4f} | {b.count:6d}"
                    )

        if self.per_class_ece:
            print(f"\n  Per-class ECE:")
            for name, ece in sorted(self.per_class_ece.items(), key=lambda x: -x[1]):
                print(f"    {name:20s}: {ece:.6f}")

        print(f"{'='*60}\n")

    def to_dict(self) -> Dict[str, Any]:
        return {
            'ece': float(self.ece),
            'mce': float(self.mce),
            'ace': float(self.ace),
            'overconfidence_ratio': float(self.overconfidence_ratio),
            'per_class_ece': {k: float(v) for k, v in self.per_class_ece.items()},
            'n_samples': self.n_samples,
            'n_bins': self.n_bins,
        }


# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    Compute Expected Calibration Error (ECE).

    ECE = Σ (|B_m| / N) × |acc(B_m) - conf(B_m)|

    where B_m is the set of samples in bin m.

    Parameters
    ----------
    y_true : np.ndarray
        True labels, shape ``(n,)``.
    y_proba : np.ndarray
        Predicted probabilities, shape ``(n, n_classes)`` or ``(n,)``
        (for binary / argmax confidence).
    n_bins : int
        Number of bins.

    Returns
    -------
    float
        ECE value in [0, 1].
    """
    confidences, accuracies = _extract_confidence_accuracy(y_true, y_proba)

    if len(confidences) == 0:
        return 0.0

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(confidences)

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences >= lo) & (confidences < hi)
        if i == n_bins - 1:  # include upper boundary in last bin
            mask = (confidences >= lo) & (confidences <= hi)

        count = mask.sum()
        if count > 0:
            avg_conf = confidences[mask].mean()
            avg_acc = accuracies[mask].mean()
            ece += (count / n) * abs(avg_acc - avg_conf)

    return float(ece)


def reliability_diagram_data(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 15,
) -> List[ReliabilityBin]:
    """
    Compute data for a reliability diagram.

    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_proba : np.ndarray
        Predicted probabilities.
    n_bins : int
        Number of bins.

    Returns
    -------
    list of ReliabilityBin
    """
    confidences, accuracies = _extract_confidence_accuracy(y_true, y_proba)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bins = []

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences >= lo) & (confidences < hi)
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)

        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(accuracies[mask].mean())
        else:
            avg_conf = float((lo + hi) / 2)
            avg_acc = 0.0

        bins.append(ReliabilityBin(
            bin_lower=float(lo),
            bin_upper=float(hi),
            bin_mid=float((lo + hi) / 2),
            avg_confidence=avg_conf,
            avg_accuracy=avg_acc,
            count=count,
            gap=abs(avg_acc - avg_conf) if count > 0 else 0.0,
        ))

    return bins


def _extract_confidence_accuracy(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract per-sample confidence and correctness.

    Parameters
    ----------
    y_true : np.ndarray
        True labels, shape ``(n,)``.
    y_proba : np.ndarray
        Predicted probabilities.

    Returns
    -------
    (confidences, accuracies)
        Both shape ``(n,)``.  Accuracies are 0/1 per sample.
    """
    y_true = np.asarray(y_true)

    if y_proba.ndim == 2:
        # Multi-class: confidence = max predicted probability
        confidences = np.max(y_proba, axis=1)
        predictions = np.argmax(y_proba, axis=1)
    else:
        # Already confidence scores
        confidences = np.asarray(y_proba)
        predictions = (confidences >= 0.5).astype(int)

    accuracies = (predictions == y_true).astype(np.float64)

    return confidences, accuracies


# =============================================================================
# CALIBRATION ANALYSER
# =============================================================================

class CalibrationAnalyser:
    """
    Comprehensive calibration analysis.

    Parameters
    ----------
    n_bins : int
        Number of bins for reliability diagrams and ECE.
    """

    def __init__(self, n_bins: int = 15):
        self.n_bins = n_bins

    def analyse(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        class_names: Optional[List[str]] = None,
    ) -> CalibrationResult:
        """
        Run full calibration analysis.

        Parameters
        ----------
        y_true : np.ndarray
            True labels (integer-encoded).
        y_proba : np.ndarray
            Predicted probabilities, shape ``(n, n_classes)``.
        class_names : list of str, optional
            Class names for per-class analysis.

        Returns
        -------
        CalibrationResult
        """
        y_true = np.asarray(y_true)
        y_proba = np.asarray(y_proba)
        n_samples = len(y_true)

        # Overall calibration
        ece = expected_calibration_error(y_true, y_proba, self.n_bins)
        bins = reliability_diagram_data(y_true, y_proba, self.n_bins)

        # MCE and ACE
        non_empty_bins = [b for b in bins if b.count > 0]
        mce = max(b.gap for b in non_empty_bins) if non_empty_bins else 0.0
        ace = np.mean([b.gap for b in non_empty_bins]) if non_empty_bins else 0.0

        # Overconfidence ratio
        overconf_bins = [b for b in non_empty_bins if b.avg_confidence > b.avg_accuracy]
        overconf_ratio = len(overconf_bins) / len(non_empty_bins) if non_empty_bins else 0

        # Per-class ECE (One-vs-Rest)
        per_class_ece = {}
        if y_proba.ndim == 2 and class_names is not None:
            unique_labels = sorted(np.unique(y_true))
            for i, label in enumerate(unique_labels):
                if i < y_proba.shape[1] and i < len(class_names):
                    # Binary: this class vs rest
                    y_binary = (y_true == label).astype(int)
                    p_class = y_proba[:, i]

                    # Create binary proba matrix
                    p_binary = np.column_stack([1 - p_class, p_class])
                    class_ece = expected_calibration_error(y_binary, p_binary, self.n_bins)
                    per_class_ece[class_names[i]] = float(class_ece)

        result = CalibrationResult(
            ece=float(ece),
            mce=float(mce),
            ace=float(ace),
            overconfidence_ratio=float(overconf_ratio),
            bins=bins,
            per_class_ece=per_class_ece,
            n_samples=n_samples,
            n_bins=self.n_bins,
            metadata={
                'n_non_empty_bins': len(non_empty_bins),
            },
        )

        logger.info(
            "Calibration: ECE=%.6f, MCE=%.6f, overconf=%.0f%%",
            ece, mce, overconf_ratio * 100,
        )

        return result

    def compare_calibration(
        self,
        results: Dict[str, CalibrationResult],
    ) -> pd.DataFrame:
        """
        Compare calibration across multiple models.

        Parameters
        ----------
        results : dict
            {model_name: CalibrationResult}

        Returns
        -------
        pd.DataFrame
            Comparison table.
        """
        records = []
        for name, res in results.items():
            records.append({
                'model': name,
                'ECE': res.ece,
                'MCE': res.mce,
                'ACE': res.ace,
                'overconfidence_ratio': res.overconfidence_ratio,
            })

        df = pd.DataFrame(records)
        df = df.sort_values('ECE').reset_index(drop=True)
        return df


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing calibration analysis...")
    print("=" * 60)

    np.random.seed(42)
    n_samples = 1000
    n_classes = 5
    class_names = ['PE', 'PP', 'PS', 'PET', 'PVC']

    # Generate labels and probabilities
    y_true = np.random.randint(0, n_classes, n_samples)

    # Well-calibrated model (probabilities match accuracy)
    y_proba_good = np.random.dirichlet(np.ones(n_classes) * 0.5, n_samples)
    for i in range(n_samples):
        y_proba_good[i, y_true[i]] += 3.0  # boost correct class
    y_proba_good = y_proba_good / y_proba_good.sum(axis=1, keepdims=True)

    # Overconfident model
    y_proba_over = y_proba_good.copy()
    y_proba_over = y_proba_over ** 0.3  # flatten → overconfident
    y_proba_over = y_proba_over / y_proba_over.sum(axis=1, keepdims=True)

    # Test ECE
    print("\n--- ECE ---")
    ece_good = expected_calibration_error(y_true, y_proba_good)
    ece_over = expected_calibration_error(y_true, y_proba_over)
    print(f"  Good model ECE: {ece_good:.6f}")
    print(f"  Overconfident ECE: {ece_over:.6f}")
    assert 0 <= ece_good <= 1
    assert 0 <= ece_over <= 1
    print(f"  ✓ ECE values valid")

    # Test reliability diagram data
    print("\n--- Reliability Diagram ---")
    bins = reliability_diagram_data(y_true, y_proba_good, n_bins=10)
    assert len(bins) == 10
    non_empty = [b for b in bins if b.count > 0]
    print(f"  Bins: {len(bins)} total, {len(non_empty)} non-empty")
    print(f"  ✓ Reliability data computed")

    # Test full analyser
    print("\n--- CalibrationAnalyser ---")
    analyser = CalibrationAnalyser(n_bins=10)

    result_good = analyser.analyse(y_true, y_proba_good, class_names)
    result_good.print_summary()

    assert result_good.ece >= 0
    assert result_good.mce >= result_good.ece  # MCE >= ECE always
    assert len(result_good.per_class_ece) == n_classes
    print(f"  ✓ Good model analysis complete")

    result_over = analyser.analyse(y_true, y_proba_over, class_names)
    print(f"  Overconfident: ECE={result_over.ece:.6f}, overconf={result_over.overconfidence_ratio:.0%}")

    # Test comparison
    print("\n--- Calibration Comparison ---")
    comparison = analyser.compare_calibration({
        'Well-calibrated': result_good,
        'Overconfident': result_over,
    })
    print(comparison.to_string(index=False))
    assert len(comparison) == 2
    print(f"  ✓ Comparison table generated")

    # Test serialisation
    d = result_good.to_dict()
    assert 'ece' in d
    assert 'per_class_ece' in d
    print(f"  ✓ Serialisation OK")

    print("\n✅ All calibration tests passed!")