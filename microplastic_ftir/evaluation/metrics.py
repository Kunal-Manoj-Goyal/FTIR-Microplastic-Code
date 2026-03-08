#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Classification Metrics for Microplastic FTIR
==============================================

Computes a comprehensive suite of multi-class classification metrics
and packages them in a structured ``ClassificationMetrics`` object.

Metrics computed:
    - Accuracy
    - Macro / Weighted F1
    - Macro / Weighted Precision and Recall
    - ROC-AUC (One-vs-Rest, macro)
    - Cohen's Kappa
    - Matthews Correlation Coefficient (MCC)
    - Per-class precision, recall, F1, support
    - Confusion matrix (raw and normalised)
    - Per-class ROC curves and AUC

Usage:
------
    >>> from microplastic_ftir.evaluation.metrics import compute_all_metrics
    >>>
    >>> metrics = compute_all_metrics(y_true, y_pred, y_proba, class_names)
    >>> print(metrics.summary)
    >>> print(metrics.macro_f1)
"""

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    cohen_kappa_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    auc,
    log_loss,
)

from microplastic_ftir.utils.logging_utils import get_logger, log_metric

logger = get_logger(__name__)


# =============================================================================
# RESULT DATACLASS
# =============================================================================

@dataclass
class ClassificationMetrics:
    """
    Container for all classification metrics.

    Attributes
    ----------
    accuracy : float
    macro_f1 : float
    weighted_f1 : float
    macro_precision : float
    macro_recall : float
    weighted_precision : float
    weighted_recall : float
    cohen_kappa : float
    mcc : float
    roc_auc_macro : float or None
    log_loss_value : float or None
    confusion_matrix_raw : np.ndarray
    confusion_matrix_normalised : np.ndarray
    per_class : pd.DataFrame
    roc_curves : dict or None
    class_names : list of str
    n_samples : int
    n_classes : int
    summary : dict
    """
    accuracy: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    weighted_precision: float = 0.0
    weighted_recall: float = 0.0
    cohen_kappa: float = 0.0
    mcc: float = 0.0
    roc_auc_macro: Optional[float] = None
    log_loss_value: Optional[float] = None
    confusion_matrix_raw: Optional[np.ndarray] = None
    confusion_matrix_normalised: Optional[np.ndarray] = None
    per_class: Optional[pd.DataFrame] = None
    roc_curves: Optional[Dict[str, Dict[str, np.ndarray]]] = None
    class_names: List[str] = field(default_factory=list)
    n_samples: int = 0
    n_classes: int = 0
    summary: Dict[str, Any] = field(default_factory=dict)

    def print_summary(self, top_n_confused: int = 5):
        """Print a formatted summary."""
        print(f"\n{'='*70}")
        print(f"CLASSIFICATION METRICS SUMMARY")
        print(f"{'='*70}")
        print(f"  Samples:    {self.n_samples}")
        print(f"  Classes:    {self.n_classes}")
        print(f"{'─'*70}")
        print(f"  Accuracy:          {self.accuracy:.6f}")
        print(f"  Macro F1:          {self.macro_f1:.6f}")
        print(f"  Weighted F1:       {self.weighted_f1:.6f}")
        print(f"  Macro Precision:   {self.macro_precision:.6f}")
        print(f"  Macro Recall:      {self.macro_recall:.6f}")
        print(f"  Cohen's Kappa:     {self.cohen_kappa:.6f}")
        print(f"  MCC:               {self.mcc:.6f}")
        if self.roc_auc_macro is not None:
            print(f"  ROC-AUC (macro):   {self.roc_auc_macro:.6f}")
        if self.log_loss_value is not None:
            print(f"  Log Loss:          {self.log_loss_value:.6f}")

        if self.per_class is not None:
            print(f"\n{'─'*70}")
            print("  Per-Class Metrics:")
            print(self.per_class.to_string(index=True))

        # Top confused pairs
        if self.confusion_matrix_raw is not None and len(self.class_names) > 1:
            print(f"\n{'─'*70}")
            print(f"  Top-{top_n_confused} Confused Pairs:")
            pairs = self._top_confused_pairs(top_n_confused)
            for true_cls, pred_cls, count, pct in pairs:
                print(f"    {true_cls:>15s} → {pred_cls:<15s}: {count:4d} ({pct:.1f}%)")

        print(f"{'='*70}\n")

    def _top_confused_pairs(
        self, top_n: int = 5,
    ) -> List[Tuple[str, str, int, float]]:
        """Get the most confused class pairs."""
        cm = self.confusion_matrix_raw
        pairs = []
        for i in range(len(self.class_names)):
            for j in range(len(self.class_names)):
                if i != j and cm[i, j] > 0:
                    total_true = cm[i].sum()
                    pct = cm[i, j] / total_true * 100 if total_true > 0 else 0
                    pairs.append((
                        self.class_names[i],
                        self.class_names[j],
                        int(cm[i, j]),
                        pct,
                    ))
        pairs.sort(key=lambda x: -x[2])
        return pairs[:top_n]

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to dictionary."""
        d = {
            'accuracy': float(self.accuracy),
            'macro_f1': float(self.macro_f1),
            'weighted_f1': float(self.weighted_f1),
            'macro_precision': float(self.macro_precision),
            'macro_recall': float(self.macro_recall),
            'weighted_precision': float(self.weighted_precision),
            'weighted_recall': float(self.weighted_recall),
            'cohen_kappa': float(self.cohen_kappa),
            'mcc': float(self.mcc),
            'roc_auc_macro': float(self.roc_auc_macro) if self.roc_auc_macro is not None else None,
            'log_loss': float(self.log_loss_value) if self.log_loss_value is not None else None,
            'n_samples': self.n_samples,
            'n_classes': self.n_classes,
            'class_names': self.class_names,
        }
        if self.per_class is not None:
            d['per_class'] = self.per_class.to_dict(orient='index')
        if self.confusion_matrix_raw is not None:
            d['confusion_matrix'] = self.confusion_matrix_raw.tolist()
        return d


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    label_encoder: Optional[Dict[str, int]] = None,
) -> ClassificationMetrics:
    """
    Compute all classification metrics.

    Parameters
    ----------
    y_true : np.ndarray
        True labels (integer-encoded), shape ``(n_samples,)``.
    y_pred : np.ndarray
        Predicted labels, shape ``(n_samples,)``.
    y_proba : np.ndarray, optional
        Predicted probabilities, shape ``(n_samples, n_classes)``.
    class_names : list of str, optional
        Ordered class names.  Inferred if None.
    label_encoder : dict, optional
        {class_name: int_code} for decoding labels.

    Returns
    -------
    ClassificationMetrics
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Determine class names
    unique_labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
    n_classes = len(unique_labels)

    if class_names is None:
        if label_encoder is not None:
            decoder = {v: k for k, v in label_encoder.items()}
            class_names = [decoder.get(i, str(i)) for i in unique_labels]
        else:
            class_names = [str(i) for i in unique_labels]

    n_samples = len(y_true)

    # ----- Core metrics --------------------------------------------------
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    macro_prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    weighted_rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    kappa = cohen_kappa_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)

    # ----- Probability-dependent metrics ---------------------------------
    roc_auc = None
    ll = None
    roc_curves_data = None

    if y_proba is not None:
        try:
            if n_classes == 2:
                roc_auc = roc_auc_score(y_true, y_proba[:, 1])
            else:
                roc_auc = roc_auc_score(
                    y_true, y_proba,
                    multi_class='ovr', average='macro',
                    labels=unique_labels,
                )
        except Exception as e:
            logger.debug("ROC-AUC failed: %s", e)

        try:
            ll = log_loss(y_true, y_proba, labels=unique_labels)
        except Exception as e:
            logger.debug("Log loss failed: %s", e)

        try:
            roc_curves_data = compute_roc_curves(y_true, y_proba, class_names, unique_labels)
        except Exception as e:
            logger.debug("ROC curves failed: %s", e)

    # ----- Confusion matrix ----------------------------------------------
    cm_raw = compute_confusion_matrix(y_true, y_pred, unique_labels)
    cm_norm = cm_raw.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    cm_norm = cm_norm / row_sums

    # ----- Per-class metrics ---------------------------------------------
    per_class_df = compute_per_class_metrics(y_true, y_pred, class_names, unique_labels)

    # ----- Summary dict --------------------------------------------------
    summary = {
        'accuracy': acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'cohen_kappa': kappa,
        'mcc': mcc,
        'roc_auc_macro': roc_auc,
    }

    # Log
    for metric_name, value in summary.items():
        if value is not None:
            log_metric(logger, metric_name, value)

    return ClassificationMetrics(
        accuracy=acc,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        macro_precision=macro_prec,
        macro_recall=macro_rec,
        weighted_precision=weighted_prec,
        weighted_recall=weighted_rec,
        cohen_kappa=kappa,
        mcc=mcc,
        roc_auc_macro=roc_auc,
        log_loss_value=ll,
        confusion_matrix_raw=cm_raw,
        confusion_matrix_normalised=cm_norm,
        per_class=per_class_df,
        roc_curves=roc_curves_data,
        class_names=class_names,
        n_samples=n_samples,
        n_classes=n_classes,
        summary=summary,
    )


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[int]] = None,
) -> np.ndarray:
    """
    Compute confusion matrix.

    Parameters
    ----------
    y_true, y_pred : np.ndarray
        True and predicted labels.
    labels : list of int, optional
        Label ordering.

    Returns
    -------
    np.ndarray
        Confusion matrix, shape ``(n_classes, n_classes)``.
    """
    if labels is None:
        labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
    return confusion_matrix(y_true, y_pred, labels=labels)


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    labels: Optional[List[int]] = None,
) -> pd.DataFrame:
    """
    Compute per-class precision, recall, F1, and support.

    Returns
    -------
    pd.DataFrame
        Indexed by class name.
    """
    if labels is None:
        labels = sorted(np.unique(np.concatenate([y_true, y_pred])))

    prec_per = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    rec_per = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1_per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    # Support (number of true instances per class)
    support = np.array([np.sum(y_true == lbl) for lbl in labels])

    # Ensure we have the right number of names
    if len(class_names) != len(labels):
        class_names = [str(l) for l in labels]

    df = pd.DataFrame({
        'precision': prec_per,
        'recall': rec_per,
        'f1_score': f1_per,
        'support': support.astype(int),
    }, index=class_names)

    df = df.sort_values('f1_score', ascending=False)
    return df


def compute_roc_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: List[str],
    labels: Optional[List[int]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Compute per-class ROC curves (One-vs-Rest).

    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_proba : np.ndarray
        Predicted probabilities, shape ``(n, n_classes)``.
    class_names : list of str
        Class names.
    labels : list of int, optional
        Label ordering.

    Returns
    -------
    dict
        {class_name: {'fpr': array, 'tpr': array, 'auc': float}}
    """
    if labels is None:
        labels = sorted(np.unique(y_true))

    results = {}

    for i, (label, name) in enumerate(zip(labels, class_names)):
        # Binary: this class vs rest
        y_binary = (y_true == label).astype(int)

        if i < y_proba.shape[1]:
            scores = y_proba[:, i]
        else:
            continue

        if y_binary.sum() == 0 or y_binary.sum() == len(y_binary):
            continue

        try:
            fpr, tpr, _ = roc_curve(y_binary, scores)
            roc_auc_val = auc(fpr, tpr)
            results[name] = {
                'fpr': fpr,
                'tpr': tpr,
                'auc': float(roc_auc_val),
            }
        except Exception:
            pass

    return results


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing classification metrics...")
    print("=" * 60)

    np.random.seed(42)
    n_samples = 500
    n_classes = 5
    class_names = ['PE', 'PP', 'PS', 'PET', 'PVC']

    # Simulate predictions (mostly correct)
    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred = y_true.copy()
    # Introduce some errors
    error_mask = np.random.rand(n_samples) < 0.15
    y_pred[error_mask] = np.random.randint(0, n_classes, error_mask.sum())

    # Simulate probabilities
    y_proba = np.random.dirichlet(np.ones(n_classes) * 2, n_samples)
    # Make probabilities somewhat aligned with predictions
    for i in range(n_samples):
        y_proba[i, y_pred[i]] += 2
    y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)

    # Compute metrics
    metrics = compute_all_metrics(y_true, y_pred, y_proba, class_names)
    metrics.print_summary()

    # Verify values
    assert 0 < metrics.accuracy < 1
    assert 0 < metrics.macro_f1 < 1
    assert metrics.confusion_matrix_raw.shape == (n_classes, n_classes)
    assert metrics.per_class is not None
    assert len(metrics.per_class) == n_classes
    assert metrics.roc_auc_macro is not None
    print(f"✓ Metrics validated")

    # Test serialisation
    d = metrics.to_dict()
    assert 'accuracy' in d
    assert 'per_class' in d
    assert 'confusion_matrix' in d
    print(f"✓ Serialisation OK ({len(d)} keys)")

    # Test without probabilities
    metrics_noproba = compute_all_metrics(y_true, y_pred, class_names=class_names)
    assert metrics_noproba.roc_auc_macro is None
    assert metrics_noproba.log_loss_value is None
    print(f"✓ Without probabilities OK")

    # Test confusion matrix
    cm = compute_confusion_matrix(y_true, y_pred)
    assert cm.shape == (n_classes, n_classes)
    assert cm.sum() == n_samples
    print(f"✓ Confusion matrix: shape={cm.shape}, total={cm.sum()}")

    # Test per-class
    pc = compute_per_class_metrics(y_true, y_pred, class_names)
    assert 'precision' in pc.columns
    assert 'recall' in pc.columns
    assert 'f1_score' in pc.columns
    assert 'support' in pc.columns
    print(f"✓ Per-class metrics: {pc.shape}")

    # Test ROC curves
    rocs = compute_roc_curves(y_true, y_proba, class_names)
    assert len(rocs) > 0
    for name, data in rocs.items():
        assert 'fpr' in data
        assert 'tpr' in data
        assert 'auc' in data
        assert 0 <= data['auc'] <= 1
    print(f"✓ ROC curves: {len(rocs)} classes")

    print("\n✅ All classification metrics tests passed!")