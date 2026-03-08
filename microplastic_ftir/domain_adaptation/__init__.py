#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Domain Adaptation Package for Microplastic FTIR Classification
================================================================

Few-shot fine-tuning to recover model performance when transferring
from pristine laboratory spectra to environmentally weathered samples.

Supports Hypothesis H4: minimal weathered data (5%, 10%, 20%) yields
a significant "recovery curve" for model accuracy.

Modules:
    - few_shot: Few-shot fine-tuning protocols for both traditional
      and deep learning models, with recovery curve generation

Usage:
------
    >>> from microplastic_ftir.domain_adaptation import FewShotAdapter
    >>>
    >>> adapter = FewShotAdapter(config)
    >>> recovery = adapter.run_recovery_experiment(
    ...     model, X_pristine, y_pristine,
    ...     X_weathered, y_weathered,
    ...     ratios=[0.0, 0.05, 0.10, 0.20],
    ... )
    >>> recovery.print_summary()
"""

from microplastic_ftir.domain_adaptation.few_shot import (
    FewShotAdapter,
    RecoveryCurveResult,
)

__all__ = [
    "FewShotAdapter",
    "RecoveryCurveResult",
]