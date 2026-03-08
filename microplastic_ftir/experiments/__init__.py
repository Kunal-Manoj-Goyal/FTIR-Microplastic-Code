#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Experiments Package for Microplastic FTIR Classification
==========================================================

Orchestration scripts that wire together all modules into
complete experiment workflows:
    - run_preprocessing_study: Preprocessing ablation (H2)
    - run_model_comparison: Standard stratified evaluation
    - run_lodo_evaluation: Leave-One-Dataset-Out (H1)
    - run_domain_shift: Pristine → Weathered + recovery (H3, H4)
    - run_hyperparameter_tuning: Optuna tuning for all models

Each ``run_*`` function accepts a Config, a SessionManager, and
pre-loaded data, and returns structured results.

Usage:
------
    >>> from microplastic_ftir.experiments import (
    ...     run_preprocessing_study,
    ...     run_model_comparison,
    ...     run_lodo_evaluation,
    ...     run_domain_shift,
    ...     run_hyperparameter_tuning,
    ... )
"""

from microplastic_ftir.experiments.run_preprocessing_study import run_preprocessing_study
from microplastic_ftir.experiments.run_model_comparison import run_model_comparison
from microplastic_ftir.experiments.run_lodo_evaluation import run_lodo_evaluation
from microplastic_ftir.experiments.run_domain_shift import run_domain_shift
from microplastic_ftir.experiments.run_hyperparameter_tuning import run_hyperparameter_tuning

__all__ = [
    "run_preprocessing_study",
    "run_model_comparison",
    "run_lodo_evaluation",
    "run_domain_shift",
    "run_hyperparameter_tuning",
]