#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Models Package for Microplastic FTIR Classification
=====================================================

Provides both traditional ML and deep learning model architectures:
    - hyperparameter_spaces: Optuna search spaces for all models
    - traditional: Random Forest, SVM, XGBoost, LightGBM, Decision Tree
    - deep_learning: 1D-CNN, Spectral-SE-CNN (Squeeze-and-Excitation)

Design Philosophy:
    All models expose a unified interface via factory functions
    that return either sklearn-compatible estimators or PyTorch
    nn.Module subclasses, enabling consistent downstream usage
    in tuning, evaluation, and interpretation.

Usage:
------
    >>> from microplastic_ftir.models import (
    ...     get_traditional_model, get_deep_learning_model,
    ...     list_traditional_models, list_deep_learning_models,
    ... )
    >>>
    >>> rf = get_traditional_model('random_forest', config=config)
    >>> rf.fit(X_train, y_train)
    >>>
    >>> se_cnn = get_deep_learning_model('se_cnn', n_features=1800, n_classes=12)
"""

from microplastic_ftir.models.traditional import (
    get_traditional_model,
    list_traditional_models,
    TraditionalModelWrapper,
)

from microplastic_ftir.models.deep_learning import (
    get_deep_learning_model,
    list_deep_learning_models,
    CNN1D,
    SpectralSECNN,
    DeepLearningTrainer,
)

from microplastic_ftir.models.hyperparameter_spaces import (
    get_search_space,
    get_all_search_spaces,
    list_tunable_models,
)

__all__ = [
    # Traditional
    "get_traditional_model",
    "list_traditional_models",
    "TraditionalModelWrapper",
    # Deep learning
    "get_deep_learning_model",
    "list_deep_learning_models",
    "CNN1D",
    "SpectralSECNN",
    "DeepLearningTrainer",
    # Hyperparameter spaces
    "get_search_space",
    "get_all_search_spaces",
    "list_tunable_models",
]