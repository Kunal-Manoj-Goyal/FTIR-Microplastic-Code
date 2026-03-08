#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluation Package for Microplastic FTIR Classification
=========================================================

Comprehensive model evaluation with:
    - metrics: Multi-class classification metrics (F1, accuracy, AUC,
      Cohen's kappa, per-class precision/recall, confusion matrices)
    - statistical_tests: Hypothesis testing (bootstrapped CIs, Wilcoxon,
      McNemar, Cohen's d, Benjamini-Hochberg correction)
    - calibration: Probability calibration assessment (reliability
      diagrams, Expected Calibration Error)

Design:
    All evaluation functions accept raw predictions and labels (numpy
    arrays) and return structured result objects.  This decouples
    evaluation logic from model internals, so the same functions work
    for traditional ML, deep learning, LODO folds, and domain-shift
    experiments.

Usage:
------
    >>> from microplastic_ftir.evaluation import (
    ...     ClassificationMetrics, compute_all_metrics,
    ...     StatisticalComparator, CalibrationAnalyser,
    ... )
    >>>
    >>> metrics = compute_all_metrics(y_true, y_pred, y_proba, class_names)
    >>> metrics.print_summary()
    >>>
    >>> comparator = StatisticalComparator()
    >>> comparison = comparator.compare_models(results_dict)
"""

from microplastic_ftir.evaluation.metrics import (
    ClassificationMetrics,
    compute_all_metrics,
    compute_confusion_matrix,
    compute_per_class_metrics,
    compute_roc_curves,
)

from microplastic_ftir.evaluation.statistical_tests import (
    StatisticalComparator,
    BootstrapCI,
    bootstrap_confidence_interval,
    cohens_d,
    wilcoxon_signed_rank,
    mcnemar_test,
    benjamini_hochberg,
)

from microplastic_ftir.evaluation.calibration import (
    CalibrationAnalyser,
    expected_calibration_error,
    reliability_diagram_data,
)

__all__ = [
    # Metrics
    "ClassificationMetrics",
    "compute_all_metrics",
    "compute_confusion_matrix",
    "compute_per_class_metrics",
    "compute_roc_curves",
    # Statistical tests
    "StatisticalComparator",
    "BootstrapCI",
    "bootstrap_confidence_interval",
    "cohens_d",
    "wilcoxon_signed_rank",
    "mcnemar_test",
    "benjamini_hochberg",
    # Calibration
    "CalibrationAnalyser",
    "expected_calibration_error",
    "reliability_diagram_data",
]