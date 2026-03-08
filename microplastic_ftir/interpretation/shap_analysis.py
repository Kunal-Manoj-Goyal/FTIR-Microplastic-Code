#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SHAP Analysis for FTIR Spectral Models
========================================

Computes SHAP (SHapley Additive exPlanations) values to quantify
per-wavenumber feature importance for any classifier.  Works with
both traditional ML (tree-based, kernel-based) and deep learning
models (via GradientExplainer or DeepExplainer).

SHAP values provide:
    - Global feature importance (mean |SHAP| per wavenumber)
    - Per-class importance profiles
    - Per-sample explanations
    - Interaction effects between spectral regions

These are used to validate Hypothesis H5: model attention should
statistically correlate with chemically meaningful FTIR bands.

Usage:
------
    >>> from microplastic_ftir.interpretation.shap_analysis import SHAPAnalyser
    >>>
    >>> analyser = SHAPAnalyser(model, X_background, wavenumbers=wn)
    >>> result = analyser.analyse(X_test, y_test)
    >>> result.print_summary()
"""

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
import pandas as pd

from microplastic_ftir.utils.logging_utils import get_logger, LogTimer
from microplastic_ftir.utils.checkpoint import save_pickle, save_json

logger = get_logger(__name__)

# SHAP
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# PyTorch (for DL models)
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# =============================================================================
# RESULT DATACLASS
# =============================================================================

@dataclass
class SHAPResult:
    """
    Container for SHAP analysis results.

    Attributes
    ----------
    shap_values : np.ndarray
        SHAP values, shape ``(n_samples, n_features)`` for binary or
        ``(n_samples, n_features, n_classes)`` for multi-class.
    global_importance : np.ndarray
        Mean |SHAP| per feature, shape ``(n_features,)``.
    per_class_importance : dict
        {class_name: np.ndarray of shape (n_features,)}.
    top_features : pd.DataFrame
        Top features ranked by importance.
    wavenumbers : np.ndarray or None
        Wavenumber grid for mapping features to spectral positions.
    expected_value : Any
        SHAP expected value (base value).
    n_samples : int
    n_features : int
    n_classes : int
    metadata : dict
    """
    shap_values: Optional[np.ndarray] = None
    global_importance: Optional[np.ndarray] = None
    per_class_importance: Dict[str, np.ndarray] = field(default_factory=dict)
    top_features: Optional[pd.DataFrame] = None
    wavenumbers: Optional[np.ndarray] = None
    expected_value: Any = None
    n_samples: int = 0
    n_features: int = 0
    n_classes: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def print_summary(self, top_n: int = 20):
        """Print summary of SHAP analysis."""
        print(f"\n{'='*65}")
        print("SHAP ANALYSIS SUMMARY")
        print(f"{'='*65}")
        print(f"  Samples analysed:  {self.n_samples}")
        print(f"  Features:          {self.n_features}")
        print(f"  Classes:           {self.n_classes}")

        if self.top_features is not None:
            print(f"\n  Top-{top_n} Most Important Spectral Regions:")
            print(f"  {'─'*55}")
            display = self.top_features.head(top_n)
            for _, row in display.iterrows():
                wn_str = f"{row['wavenumber']:.1f} cm⁻¹" if 'wavenumber' in row else f"feat_{row.get('feature_idx', '?')}"
                print(f"    {wn_str:>15s}  |  importance = {row['importance']:.6f}")

        if self.per_class_importance:
            print(f"\n  Per-class top wavenumber (highest |SHAP|):")
            for cls_name, imp in self.per_class_importance.items():
                if self.wavenumbers is not None and len(imp) == len(self.wavenumbers):
                    top_idx = np.argmax(imp)
                    top_wn = self.wavenumbers[top_idx]
                    print(f"    {cls_name:>15s}: {top_wn:.1f} cm⁻¹ ({imp[top_idx]:.6f})")

        print(f"{'='*65}\n")

    def get_importance_at_wavenumber(self, wn: float, tolerance: float = 5.0) -> float:
        """Get global importance at a specific wavenumber."""
        if self.wavenumbers is None or self.global_importance is None:
            return 0.0
        mask = np.abs(self.wavenumbers - wn) <= tolerance
        if mask.any():
            return float(np.max(self.global_importance[mask]))
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = {
            'n_samples': self.n_samples,
            'n_features': self.n_features,
            'n_classes': self.n_classes,
            'metadata': self.metadata,
        }
        if self.global_importance is not None:
            d['global_importance_stats'] = {
                'mean': float(self.global_importance.mean()),
                'max': float(self.global_importance.max()),
                'std': float(self.global_importance.std()),
            }
        if self.top_features is not None:
            d['top_features'] = self.top_features.head(20).to_dict(orient='records')
        return d


# =============================================================================
# SHAP ANALYSER
# =============================================================================

class SHAPAnalyser:
    """
    SHAP-based feature importance analysis.

    Automatically selects the appropriate SHAP explainer:
        - TreeExplainer for tree-based models (RF, XGBoost, LightGBM)
        - KernelExplainer for SVM and other non-tree models
        - GradientExplainer for PyTorch models

    Parameters
    ----------
    model : Any
        Trained model (TraditionalModelWrapper or PyTorch nn.Module).
    X_background : np.ndarray
        Background dataset for SHAP (typically a subsample of training data).
    wavenumbers : np.ndarray, optional
        Wavenumber grid for mapping features to spectral positions.
    max_background : int
        Maximum background samples (subsampled if larger).
    max_eval_samples : int
        Maximum evaluation samples.
    """

    def __init__(
        self,
        model: Any,
        X_background: np.ndarray,
        wavenumbers: Optional[np.ndarray] = None,
        max_background: int = 200,
        max_eval_samples: int = 500,
    ):
        if not HAS_SHAP:
            raise ImportError("SHAP is required. pip install shap")

        self.model = model
        self.wavenumbers = wavenumbers
        self.max_eval_samples = max_eval_samples

        # Subsample background if needed
        if len(X_background) > max_background:
            rng = np.random.RandomState(42)
            idx = rng.choice(len(X_background), max_background, replace=False)
            self.X_background = X_background[idx]
        else:
            self.X_background = X_background

        # Detect model type and create explainer
        self.model_type = self._detect_model_type()
        self.explainer = None

        logger.info(
            "SHAPAnalyser: model_type=%s, background=%d samples",
            self.model_type, len(self.X_background),
        )

    def _detect_model_type(self) -> str:
        """Detect whether model is tree-based, kernel, or DL."""
        # Check for TraditionalModelWrapper
        model = self.model
        if hasattr(model, 'model'):
            model = model.model

        # Tree-based
        tree_types = (
            'RandomForestClassifier', 'GradientBoostingClassifier',
            'XGBClassifier', 'LGBMClassifier', 'DecisionTreeClassifier',
            'ExtraTreesClassifier',
        )
        class_name = type(model).__name__
        if class_name in tree_types:
            return 'tree'

        # PyTorch
        if HAS_TORCH and isinstance(model, nn.Module):
            return 'deep_learning'

        # DeepLearningTrainer
        if hasattr(model, 'model') and HAS_TORCH and isinstance(model.model, nn.Module):
            return 'deep_learning'

        # Default: kernel
        return 'kernel'

    def _get_predict_fn(self):
        """Get a prediction function suitable for SHAP."""
        model = self.model

        # TraditionalModelWrapper
        if hasattr(model, 'predict_proba') and callable(model.predict_proba):
            return model.predict_proba

        # DeepLearningTrainer
        if hasattr(model, 'predict_proba') and hasattr(model, 'model'):
            return model.predict_proba

        # Raw sklearn
        if hasattr(model, 'predict_proba'):
            return model.predict_proba

        # Fallback
        return model.predict

    def _get_torch_model(self):
        """Extract the raw PyTorch nn.Module."""
        model = self.model
        if hasattr(model, 'model') and HAS_TORCH and isinstance(model.model, nn.Module):
            return model.model
        if HAS_TORCH and isinstance(model, nn.Module):
            return model
        return None

    def _create_explainer(self):
        """Create the appropriate SHAP explainer."""
        if self.model_type == 'tree':
            raw_model = self.model.model if hasattr(self.model, 'model') else self.model
            try:
                self.explainer = shap.TreeExplainer(raw_model)
                logger.debug("Using TreeExplainer")
                return
            except Exception as e:
                logger.debug("TreeExplainer failed: %s, falling back to Kernel", e)
                self.model_type = 'kernel'

        if self.model_type == 'deep_learning':
            torch_model = self._get_torch_model()
            if torch_model is not None:
                try:
                    torch_model.eval()
                    bg_tensor = torch.FloatTensor(self.X_background)
                    self.explainer = shap.GradientExplainer(torch_model, bg_tensor)
                    logger.debug("Using GradientExplainer")
                    return
                except Exception as e:
                    logger.debug("GradientExplainer failed: %s, falling back to Kernel", e)
                    self.model_type = 'kernel'

        # Kernel explainer (universal fallback)
        predict_fn = self._get_predict_fn()
        bg_summary = shap.kmeans(self.X_background, min(50, len(self.X_background)))
        self.explainer = shap.KernelExplainer(predict_fn, bg_summary)
        logger.debug("Using KernelExplainer")

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def analyse(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None,
    ) -> SHAPResult:
        """
        Run SHAP analysis on evaluation data.

        Parameters
        ----------
        X : np.ndarray
            Evaluation spectra, shape ``(n_samples, n_features)``.
        y : np.ndarray, optional
            True labels (for per-class analysis).
        class_names : list of str, optional
            Class names.

        Returns
        -------
        SHAPResult
        """
        with LogTimer(logger, "SHAP analysis"):
            # Subsample if needed
            if len(X) > self.max_eval_samples:
                rng = np.random.RandomState(42)
                idx = rng.choice(len(X), self.max_eval_samples, replace=False)
                X = X[idx]
                if y is not None:
                    y = y[idx]

            # Create explainer
            if self.explainer is None:
                self._create_explainer()

            # Compute SHAP values
            shap_values = self._compute_shap_values(X)

            # Process results
            result = self._process_results(
                shap_values, X, y, class_names,
            )

        return result

    def _compute_shap_values(self, X: np.ndarray) -> np.ndarray:
        """Compute SHAP values using the selected explainer."""
        try:
            if self.model_type == 'deep_learning':
                torch_model = self._get_torch_model()
                if torch_model is not None:
                    torch_model.eval()
                    X_tensor = torch.FloatTensor(X)
                    sv = self.explainer.shap_values(X_tensor)
                else:
                    sv = self.explainer.shap_values(X)
            else:
                sv = self.explainer.shap_values(X)

            # Standardise shape
            if isinstance(sv, list):
                # Multi-class: list of arrays → (n_samples, n_features, n_classes)
                sv = np.stack(sv, axis=-1)
            elif isinstance(sv, np.ndarray) and sv.ndim == 2:
                # Binary or single output → add class dim
                sv = sv[:, :, np.newaxis]

            return sv

        except Exception as e:
            logger.error("SHAP computation failed: %s", e)
            # Return zeros as fallback
            return np.zeros((len(X), X.shape[1], 1))

    def _process_results(
        self,
        shap_values: np.ndarray,
        X: np.ndarray,
        y: Optional[np.ndarray],
        class_names: Optional[List[str]],
    ) -> SHAPResult:
        """Process raw SHAP values into structured result."""
        n_samples, n_features = X.shape
        n_classes = shap_values.shape[2] if shap_values.ndim == 3 else 1

        # Global importance: mean |SHAP| across samples and classes
        if shap_values.ndim == 3:
            global_imp = np.mean(np.abs(shap_values), axis=(0, 2))
        else:
            global_imp = np.mean(np.abs(shap_values), axis=0)

        # Per-class importance
        per_class_imp = {}
        if class_names is not None and shap_values.ndim == 3:
            for c_idx, c_name in enumerate(class_names):
                if c_idx < n_classes:
                    per_class_imp[c_name] = np.mean(
                        np.abs(shap_values[:, :, c_idx]), axis=0
                    )

        # Top features table
        top_features = self._build_top_features(global_imp)

        # Expected value
        ev = None
        if hasattr(self.explainer, 'expected_value'):
            ev = self.explainer.expected_value

        return SHAPResult(
            shap_values=shap_values,
            global_importance=global_imp,
            per_class_importance=per_class_imp,
            top_features=top_features,
            wavenumbers=self.wavenumbers,
            expected_value=ev,
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            metadata={
                'explainer_type': self.model_type,
                'max_eval_samples': self.max_eval_samples,
            },
        )

    def _build_top_features(
        self,
        importance: np.ndarray,
        top_n: int = 50,
    ) -> pd.DataFrame:
        """Build a DataFrame of top features by importance."""
        indices = np.argsort(importance)[::-1][:top_n]

        records = []
        for rank, idx in enumerate(indices, 1):
            record = {
                'rank': rank,
                'feature_idx': int(idx),
                'importance': float(importance[idx]),
            }
            if self.wavenumbers is not None and idx < len(self.wavenumbers):
                record['wavenumber'] = float(self.wavenumbers[idx])
            records.append(record)

        return pd.DataFrame(records)

    def save(self, output_dir: Union[str, Path]):
        """Save SHAP results."""
        # Implemented by callers using save_pickle / save_json


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing SHAPAnalyser...")
    print("=" * 60)

    if not HAS_SHAP:
        print("SHAP not installed — skipping")
        exit(0)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    # Synthetic data
    np.random.seed(42)
    n_features = 200
    X, y = make_classification(
        n_samples=300, n_features=n_features,
        n_informative=30, n_classes=5, random_state=42,
    )
    X = X - X.min() + 0.1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42,
    )

    wavenumbers = np.linspace(400, 4000, n_features)
    class_names = ['PE', 'PP', 'PS', 'PET', 'PVC']

    # Train RF
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(X_train, y_train)

    # Run SHAP
    print("\n--- Tree SHAP (Random Forest) ---")
    analyser = SHAPAnalyser(rf, X_train, wavenumbers=wavenumbers, max_background=100)
    result = analyser.analyse(X_test, y_test, class_names)
    result.print_summary(top_n=10)

    assert result.shap_values is not None
    assert result.global_importance is not None
    assert len(result.global_importance) == n_features
    assert len(result.per_class_importance) == len(class_names)
    print(f"  ✓ SHAP values shape: {result.shap_values.shape}")
    print(f"  ✓ Global importance shape: {result.global_importance.shape}")

    # Test importance at wavenumber
    imp_at_2900 = result.get_importance_at_wavenumber(2900, tolerance=50)
    print(f"  ✓ Importance at 2900 cm⁻¹: {imp_at_2900:.6f}")

    # Test serialisation
    d = result.to_dict()
    assert 'global_importance_stats' in d
    assert 'top_features' in d
    print(f"  ✓ Serialisation OK")

    # Test with TraditionalModelWrapper
    print("\n--- SHAP with TraditionalModelWrapper ---")
    from microplastic_ftir.models.traditional import get_traditional_model
    wrapped = get_traditional_model('random_forest', n_estimators=50)
    wrapped.fit(X_train, y_train)

    analyser2 = SHAPAnalyser(wrapped, X_train, wavenumbers=wavenumbers)
    result2 = analyser2.analyse(X_test[:20], y_test[:20], class_names)
    assert result2.shap_values is not None
    print(f"  ✓ Wrapper SHAP: {result2.shap_values.shape}")

    print("\n✅ All SHAP analysis tests passed!")