#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Interpretation Package for Microplastic FTIR Classification
=============================================================

Model interpretability tools ensuring models are "right for the
right reasons" (Hypothesis H5):
    - shap_analysis: SHAP (SHapley Additive exPlanations) for
      feature importance across all model types
    - attention_viz: SE-block attention weight extraction and
      visualisation for the SpectralSECNN
    - chemical_mapping: Statistical correlation of model-identified
      important regions with known FTIR functional groups

Usage:
------
    >>> from microplastic_ftir.interpretation import (
    ...     SHAPAnalyser, AttentionVisualiser, ChemicalMapper,
    ... )
    >>>
    >>> # SHAP for any model
    >>> shap_analyser = SHAPAnalyser(model, X_train)
    >>> shap_result = shap_analyser.analyse(X_test)
    >>>
    >>> # SE attention weights
    >>> att_vis = AttentionVisualiser(se_cnn_model, wavenumbers)
    >>> att_result = att_vis.analyse(X_test)
    >>>
    >>> # Chemical validation
    >>> mapper = ChemicalMapper(wavenumbers)
    >>> chem_result = mapper.validate_importance(importance_vector)
"""

from microplastic_ftir.interpretation.shap_analysis import SHAPAnalyser
from microplastic_ftir.interpretation.attention_viz import AttentionVisualiser
from microplastic_ftir.interpretation.chemical_mapping import ChemicalMapper

__all__ = [
    "SHAPAnalyser",
    "AttentionVisualiser",
    "ChemicalMapper",
]