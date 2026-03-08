#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Attention Visualisation for Spectral SE-CNN
=============================================

Extracts and visualises the Squeeze-and-Excitation (SE) block
attention weights from the SpectralSECNN model.  These weights
reveal *which convolutional feature maps* the network emphasises,
providing a window into which spectral regions drive classification.

Features:
    - Per-layer SE weight extraction
    - Aggregated importance across layers
    - Per-class attention profiles
    - Receptive field mapping back to wavenumber space
    - Comparison between correctly and incorrectly classified samples

Usage:
------
    >>> from microplastic_ftir.interpretation.attention_viz import AttentionVisualiser
    >>>
    >>> vis = AttentionVisualiser(se_cnn_model, wavenumbers)
    >>> result = vis.analyse(X_test, y_test)
    >>> result.print_summary()
"""

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from microplastic_ftir.utils.logging_utils import get_logger

logger = get_logger(__name__)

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
class AttentionResult:
    """
    Container for SE attention analysis results.

    Attributes
    ----------
    layer_weights : list of np.ndarray
        Per-layer attention weights, each shape ``(n_samples, n_channels)``.
    aggregated_importance : np.ndarray
        Aggregated spectral importance, shape ``(n_wavenumbers,)`` or
        approximated via receptive field mapping.
    per_class_attention : dict
        {class_name: np.ndarray} aggregated attention per class.
    correct_vs_incorrect : dict
        Attention comparison between correct and incorrect predictions.
    n_layers : int
    n_samples : int
    wavenumbers : np.ndarray or None
    metadata : dict
    """
    layer_weights: List[np.ndarray] = field(default_factory=list)
    aggregated_importance: Optional[np.ndarray] = None
    per_class_attention: Dict[str, np.ndarray] = field(default_factory=dict)
    correct_vs_incorrect: Dict[str, np.ndarray] = field(default_factory=dict)
    n_layers: int = 0
    n_samples: int = 0
    wavenumbers: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def print_summary(self):
        """Print formatted summary."""
        print(f"\n{'='*60}")
        print("SE ATTENTION ANALYSIS")
        print(f"{'='*60}")
        print(f"  Samples:   {self.n_samples}")
        print(f"  SE Layers: {self.n_layers}")

        for i, lw in enumerate(self.layer_weights):
            if lw is not None:
                print(
                    f"  Layer {i}: channels={lw.shape[1]}, "
                    f"mean_att={lw.mean():.4f}, "
                    f"std_att={lw.std():.4f}"
                )

        if self.per_class_attention:
            print(f"\n  Per-class mean attention (layer 0):")
            for cls_name, att in self.per_class_attention.items():
                print(f"    {cls_name:>15s}: mean={att.mean():.4f}, max_ch={np.argmax(att)}")

        if self.correct_vs_incorrect:
            print(f"\n  Correct vs Incorrect:")
            for key, val in self.correct_vs_incorrect.items():
                if isinstance(val, np.ndarray):
                    print(f"    {key}: mean={val.mean():.4f}")
                else:
                    print(f"    {key}: {val}")

        print(f"{'='*60}\n")

    def to_dict(self) -> Dict[str, Any]:
        d = {
            'n_layers': self.n_layers,
            'n_samples': self.n_samples,
            'metadata': self.metadata,
        }
        for i, lw in enumerate(self.layer_weights):
            if lw is not None:
                d[f'layer_{i}_shape'] = list(lw.shape)
                d[f'layer_{i}_mean'] = float(lw.mean())
        return d


# =============================================================================
# ATTENTION VISUALISER
# =============================================================================

class AttentionVisualiser:
    """
    Extract and analyse SE attention weights from SpectralSECNN.

    Parameters
    ----------
    model : nn.Module or DeepLearningTrainer
        Trained SpectralSECNN (or trainer containing one).
    wavenumbers : np.ndarray, optional
        Wavenumber grid for mapping importance to spectral positions.
    device : str, optional
        'cuda' or 'cpu'.
    batch_size : int
        Batch size for forward passes.
    """

    def __init__(
        self,
        model: Any,
        wavenumbers: Optional[np.ndarray] = None,
        device: Optional[str] = None,
        batch_size: int = 64,
    ):
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for attention visualisation")

        self.wavenumbers = wavenumbers
        self.batch_size = batch_size

        # Extract PyTorch model
        if hasattr(model, 'model') and isinstance(model.model, nn.Module):
            self.model = model.model
        elif isinstance(model, nn.Module):
            self.model = model
        else:
            raise TypeError(
                f"Expected nn.Module or DeepLearningTrainer, got {type(model)}"
            )

        # Device
        if device is not None:
            self.device = torch.device(device)
        elif next(self.model.parameters(), None) is not None:
            self.device = next(self.model.parameters()).device
        else:
            self.device = torch.device('cpu')

        self.model = self.model.to(self.device)

        # Validate SE blocks exist
        self.se_blocks = self._find_se_blocks()
        if not self.se_blocks:
            logger.warning("No SE blocks found in model")

    def _find_se_blocks(self) -> List[nn.Module]:
        """Find all SE blocks in the model."""
        se_blocks = []
        for module in self.model.modules():
            class_name = type(module).__name__
            if 'SEBlock' in class_name or 'SE' in class_name:
                if hasattr(module, '_attention_weights') or hasattr(module, 'get_attention_weights'):
                    se_blocks.append(module)

        # Also check for model-level method
        if hasattr(self.model, 'se_blocks'):
            se_blocks = list(self.model.se_blocks)

        logger.debug("Found %d SE blocks", len(se_blocks))
        return se_blocks

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def analyse(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        y_pred: Optional[np.ndarray] = None,
        class_names: Optional[List[str]] = None,
    ) -> AttentionResult:
        """
        Extract and analyse attention weights.

        Parameters
        ----------
        X : np.ndarray
            Input spectra, shape ``(n_samples, n_features)``.
        y : np.ndarray, optional
            True labels.
        y_pred : np.ndarray, optional
            Predicted labels (computed if None and y is provided).
        class_names : list of str, optional
            Class names.

        Returns
        -------
        AttentionResult
        """
        self.model.eval()
        n_samples = len(X)

        # Forward pass in batches to collect SE weights
        all_layer_weights = [[] for _ in range(len(self.se_blocks))]
        all_preds = []

        with torch.no_grad():
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                x_batch = torch.FloatTensor(X[start:end]).to(self.device)

                logits = self.model(x_batch)
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)

                # Collect SE weights
                for i, se in enumerate(self.se_blocks):
                    weights = se.get_attention_weights()
                    if weights is not None:
                        all_layer_weights[i].append(weights)

        # Stack per-layer weights
        layer_weights = []
        for layer_list in all_layer_weights:
            if layer_list:
                stacked = np.concatenate(layer_list, axis=0)
                layer_weights.append(stacked)
            else:
                layer_weights.append(None)

        # Generate predictions if needed
        if y_pred is None:
            y_pred = np.array(all_preds)

        # Aggregated importance
        aggregated = self._aggregate_importance(layer_weights, X.shape[1])

        # Per-class attention
        per_class_att = {}
        if y is not None and class_names is not None and layer_weights:
            per_class_att = self._per_class_attention(
                layer_weights, y, class_names,
            )

        # Correct vs incorrect comparison
        correct_vs_incorrect = {}
        if y is not None and layer_weights:
            correct_vs_incorrect = self._correct_vs_incorrect(
                layer_weights, y, y_pred,
            )

        return AttentionResult(
            layer_weights=layer_weights,
            aggregated_importance=aggregated,
            per_class_attention=per_class_att,
            correct_vs_incorrect=correct_vs_incorrect,
            n_layers=len(self.se_blocks),
            n_samples=n_samples,
            wavenumbers=self.wavenumbers,
            metadata={
                'model_class': type(self.model).__name__,
                'n_se_blocks': len(self.se_blocks),
                'device': str(self.device),
            },
        )

    # =========================================================================
    # PROCESSING
    # =========================================================================

    def _aggregate_importance(
        self,
        layer_weights: List[Optional[np.ndarray]],
        n_features: int,
    ) -> Optional[np.ndarray]:
        """
        Aggregate SE attention weights into a per-wavenumber importance
        score via approximate receptive field mapping.

        Strategy: for each layer, the SE weights tell us which channels
        (feature maps) are important.  We distribute each channel's
        importance uniformly across its receptive field.

        For a simpler approach, we average the SE weights across layers
        and map them back to the input dimension using interpolation.
        """
        if not any(w is not None for w in layer_weights):
            return None

        # Simple approach: for each layer, compute mean attention
        # across samples, then interpolate to n_features
        from scipy.interpolate import interp1d

        all_importance = np.zeros(n_features)
        n_contributing = 0

        for lw in layer_weights:
            if lw is None:
                continue

            # Mean across samples → (n_channels,)
            mean_att = lw.mean(axis=0)

            # Interpolate to n_features
            x_channels = np.linspace(0, 1, len(mean_att))
            x_features = np.linspace(0, 1, n_features)

            interp_fn = interp1d(x_channels, mean_att, kind='linear',
                                 fill_value='extrapolate')
            interpolated = interp_fn(x_features)
            interpolated = np.maximum(interpolated, 0)

            all_importance += interpolated
            n_contributing += 1

        if n_contributing > 0:
            all_importance /= n_contributing

        return all_importance

    def _per_class_attention(
        self,
        layer_weights: List[Optional[np.ndarray]],
        y: np.ndarray,
        class_names: List[str],
    ) -> Dict[str, np.ndarray]:
        """Compute mean attention per class using the first SE layer."""
        # Use first non-None layer
        lw = None
        for w in layer_weights:
            if w is not None:
                lw = w
                break

        if lw is None:
            return {}

        result = {}
        unique_labels = sorted(np.unique(y))

        for label in unique_labels:
            mask = y == label
            if mask.sum() == 0:
                continue

            class_att = lw[mask].mean(axis=0)  # (n_channels,)

            if label < len(class_names):
                name = class_names[label]
            else:
                name = str(label)

            result[name] = class_att

        return result

    def _correct_vs_incorrect(
        self,
        layer_weights: List[Optional[np.ndarray]],
        y: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, Any]:
        """Compare attention between correct and incorrect predictions."""
        lw = None
        for w in layer_weights:
            if w is not None:
                lw = w
                break

        if lw is None:
            return {}

        correct_mask = y == y_pred
        incorrect_mask = ~correct_mask

        result = {
            'n_correct': int(correct_mask.sum()),
            'n_incorrect': int(incorrect_mask.sum()),
        }

        if correct_mask.sum() > 0:
            result['correct_mean_attention'] = lw[correct_mask].mean(axis=0)
            result['correct_attention_entropy'] = float(
                self._attention_entropy(lw[correct_mask])
            )

        if incorrect_mask.sum() > 0:
            result['incorrect_mean_attention'] = lw[incorrect_mask].mean(axis=0)
            result['incorrect_attention_entropy'] = float(
                self._attention_entropy(lw[incorrect_mask])
            )

        # Compare entropies
        if 'correct_attention_entropy' in result and 'incorrect_attention_entropy' in result:
            result['entropy_diff'] = (
                result['incorrect_attention_entropy'] -
                result['correct_attention_entropy']
            )
            result['entropy_interpretation'] = (
                "Incorrect predictions have MORE diffuse attention"
                if result['entropy_diff'] > 0
                else "Incorrect predictions have MORE focused attention"
            )

        return result

    @staticmethod
    def _attention_entropy(weights: np.ndarray) -> float:
        """Compute mean entropy of attention weights across samples."""
        entropies = []
        for w in weights:
            # Normalise to probability distribution
            w_norm = w / (w.sum() + 1e-12)
            w_norm = np.clip(w_norm, 1e-12, None)
            entropy = -np.sum(w_norm * np.log2(w_norm))
            entropies.append(entropy)
        return float(np.mean(entropies))


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing AttentionVisualiser...")
    print("=" * 60)

    if not HAS_TORCH:
        print("PyTorch not available — skipping")
        exit(0)

    from microplastic_ftir.models.deep_learning import SpectralSECNN

    np.random.seed(42)
    n_features = 200
    n_classes = 5
    n_samples = 100
    class_names = ['PE', 'PP', 'PS', 'PET', 'PVC']

    X = np.random.randn(n_samples, n_features).astype(np.float32) * 0.1 + 0.5
    y = np.random.randint(0, n_classes, n_samples)
    wavenumbers = np.linspace(400, 4000, n_features)

    # Build model
    model = SpectralSECNN(
        n_features=n_features, n_classes=n_classes,
        filters=[16, 32], kernel_sizes=[5, 3], se_reduction=4,
    )

    # Quick train (just to have meaningful weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    model.train()
    for _ in range(5):
        x_t = torch.FloatTensor(X)
        y_t = torch.LongTensor(y)
        loss = criterion(model(x_t), y_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Analyse
    print("\n--- Attention Analysis ---")
    vis = AttentionVisualiser(model, wavenumbers=wavenumbers)
    result = vis.analyse(X, y, class_names=class_names)
    result.print_summary()

    assert result.n_layers > 0
    assert len(result.layer_weights) > 0
    print(f"  ✓ Layers: {result.n_layers}")
    for i, lw in enumerate(result.layer_weights):
        if lw is not None:
            print(f"  ✓ Layer {i} weights: {lw.shape}")
            assert lw.shape[0] == n_samples

    # Aggregated importance
    if result.aggregated_importance is not None:
        assert len(result.aggregated_importance) == n_features
        print(f"  ✓ Aggregated importance: {result.aggregated_importance.shape}")

    # Per-class
    assert len(result.per_class_attention) > 0
    print(f"  ✓ Per-class attention: {len(result.per_class_attention)} classes")

    # Correct vs incorrect
    assert 'n_correct' in result.correct_vs_incorrect
    print(f"  ✓ Correct/incorrect analysis present")

    # Test serialisation
    d = result.to_dict()
    assert 'n_layers' in d
    print(f"  ✓ Serialisation OK")

    # Test with DeepLearningTrainer wrapper
    print("\n--- With Trainer Wrapper ---")
    from microplastic_ftir.models.deep_learning import DeepLearningTrainer
    trainer = DeepLearningTrainer(model, epochs=1, batch_size=32)
    vis2 = AttentionVisualiser(trainer, wavenumbers=wavenumbers)
    result2 = vis2.analyse(X[:20])
    assert result2.n_layers > 0
    print(f"  ✓ Trainer wrapper: {result2.n_layers} layers")

    print("\n✅ All AttentionVisualiser tests passed!")