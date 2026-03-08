#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Failure Analysis Package for Microplastic FTIR Classification
===============================================================

Systematic analysis of model errors to identify:
    - Which polymer pairs are most commonly confused
    - Whether errors correlate with spectral characteristics
    - Whether errors cluster by dataset source or weathering status
    - Spectral signatures of misclassified samples

Modules:
    - taxonomy: Error taxonomy, confusion analysis, and systematic
      failure pattern identification

Usage:
------
    >>> from microplastic_ftir.failure_analysis import FailureAnalyser
    >>>
    >>> analyser = FailureAnalyser(wavenumbers=wn, class_names=names)
    >>> result = analyser.analyse(y_true, y_pred, X, metadata)
    >>> result.print_summary()
"""

from microplastic_ftir.failure_analysis.taxonomy import FailureAnalyser

__all__ = [
    "FailureAnalyser",
]