#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tuning Package for Microplastic FTIR Classification
=====================================================

Hyperparameter optimisation using Optuna with:
    - tuning_utils: Shared Optuna study management, pruning, callbacks
    - traditional_tuner: Tunes sklearn-compatible models (RF, SVM, XGB, LGBM)
    - deep_learning_tuner: Tunes PyTorch models (CNN1D, SE-CNN) with
      built-in early stopping and pruning

Design:
    Each tuner returns a ``TuningResult`` containing the best parameters,
    the best score, the full Optuna study, and a fitted model instance
    ready for evaluation.

Usage:
------
    >>> from microplastic_ftir.tuning import (
    ...     TraditionalTuner, DeepLearningTuner,
    ...     create_study, TuningResult,
    ... )
    >>>
    >>> tuner = TraditionalTuner(config)
    >>> result = tuner.tune('random_forest', X_train, y_train, X_val, y_val)
    >>> print(result.best_params)
    >>> best_model = result.best_model
"""

from microplastic_ftir.tuning.tuning_utils import (
    create_study,
    TuningResult,
    TuningCallback,
    get_pruner,
    get_sampler,
)

from microplastic_ftir.tuning.traditional_tuner import TraditionalTuner
from microplastic_ftir.tuning.deep_learning_tuner import DeepLearningTuner

__all__ = [
    # Utilities
    "create_study",
    "TuningResult",
    "TuningCallback",
    "get_pruner",
    "get_sampler",
    # Tuners
    "TraditionalTuner",
    "DeepLearningTuner",
]