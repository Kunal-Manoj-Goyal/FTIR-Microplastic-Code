#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Deep Learning Models for FTIR Spectral Classification
=======================================================

PyTorch architectures designed for 1-D spectral data:

1. **CNN1D** — Vanilla 1-D convolutional network with configurable
   depth, filter counts, and kernel sizes.

2. **SpectralSECNN** — 1-D CNN enhanced with Squeeze-and-Excitation
   (SE) blocks that provide *channel-wise attention*.  The SE weights
   reveal which convolutional feature maps (and thereby which spectral
   regions) the model considers most important — directly supporting
   Hypothesis H5 (chemical interpretability).

Also provides ``DeepLearningTrainer``, a high-level training loop with:
    - Early stopping
    - Learning rate scheduling
    - Mixed-precision support (when available)
    - Training history tracking
    - Best-model checkpointing

Usage:
------
    >>> from microplastic_ftir.models.deep_learning import (
    ...     SpectralSECNN, DeepLearningTrainer,
    ... )
    >>>
    >>> model = SpectralSECNN(n_features=1800, n_classes=12)
    >>> trainer = DeepLearningTrainer(model, config=config)
    >>> history = trainer.fit(X_train, y_train, X_val, y_val)
    >>> preds = trainer.predict(X_test)
"""

import copy
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np

from microplastic_ftir.models.hyperparameter_spaces import get_default_params
from microplastic_ftir.utils.logging_utils import get_logger, log_metric

logger = get_logger(__name__)

# PyTorch imports
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("PyTorch not available — deep learning models disabled")


# =============================================================================
# SQUEEZE-AND-EXCITATION BLOCK
# =============================================================================

if HAS_TORCH:

    class SEBlock(nn.Module):
        """
        Squeeze-and-Excitation block for 1-D convolutional features.

        Learns channel-wise attention weights that re-scale feature maps.
        These weights are interpretable: high-weight channels correspond
        to spectral patterns the network considers most discriminative.

        Parameters
        ----------
        channels : int
            Number of input channels (feature maps).
        reduction : int
            Reduction ratio for the bottleneck FC layer.

        References
        ----------
        Hu, J., Shen, L., & Sun, G. (2018).
        "Squeeze-and-Excitation Networks." CVPR.
        """

        def __init__(self, channels: int, reduction: int = 16):
            super().__init__()
            mid = max(1, channels // reduction)
            self.squeeze = nn.AdaptiveAvgPool1d(1)
            self.excitation = nn.Sequential(
                nn.Linear(channels, mid, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(mid, channels, bias=False),
                nn.Sigmoid(),
            )
            # Store last attention weights for interpretability
            self._attention_weights: Optional[torch.Tensor] = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Parameters
            ----------
            x : torch.Tensor
                Shape ``(batch, channels, length)``.

            Returns
            -------
            torch.Tensor
                Re-scaled tensor, same shape as input.
            """
            b, c, _ = x.size()
            # Squeeze: global average pooling → (b, c, 1) → (b, c)
            y = self.squeeze(x).view(b, c)
            # Excitation: FC → sigmoid → (b, c)
            y = self.excitation(y)
            # Store for interpretability
            self._attention_weights = y.detach()
            # Scale: (b, c, 1)
            y = y.view(b, c, 1)
            return x * y

        def get_attention_weights(self) -> Optional[np.ndarray]:
            """Return last-computed attention weights as numpy array."""
            if self._attention_weights is not None:
                return self._attention_weights.cpu().numpy()
            return None


    # =========================================================================
    # CNN1D — Vanilla 1-D CNN
    # =========================================================================

    class CNN1D(nn.Module):
        """
        Configurable 1-D Convolutional Neural Network for spectral data.

        Architecture::

            [Conv1D → BatchNorm → ReLU → MaxPool] × N
            → AdaptiveAvgPool → Flatten
            → FC → ReLU → Dropout → FC (logits)

        Parameters
        ----------
        n_features : int
            Length of input spectrum (number of wavenumber points).
        n_classes : int
            Number of output classes.
        filters : list of int
            Number of filters per conv layer.
        kernel_sizes : list of int
            Kernel size per conv layer.
        dropout : float
            Dropout rate before final FC.
        fc_hidden : int
            Hidden units in the penultimate FC layer.
        """

        def __init__(
            self,
            n_features: int,
            n_classes: int,
            filters: Optional[List[int]] = None,
            kernel_sizes: Optional[List[int]] = None,
            dropout: float = 0.3,
            fc_hidden: int = 128,
            **kwargs,
        ):
            super().__init__()

            self.n_features = n_features
            self.n_classes = n_classes

            if filters is None:
                filters = [32, 64, 128]
            if kernel_sizes is None:
                kernel_sizes = [7, 5, 3]

            assert len(filters) == len(kernel_sizes), (
                "filters and kernel_sizes must have the same length"
            )

            # Build conv layers
            layers = []
            in_channels = 1  # spectral input is single-channel
            for i, (f, k) in enumerate(zip(filters, kernel_sizes)):
                padding = k // 2
                layers.extend([
                    nn.Conv1d(in_channels, f, kernel_size=k, padding=padding),
                    nn.BatchNorm1d(f),
                    nn.ReLU(inplace=True),
                    nn.MaxPool1d(kernel_size=2, stride=2),
                ])
                in_channels = f

            self.conv_layers = nn.Sequential(*layers)

            # Adaptive pooling → fixed output size regardless of input length
            self.global_pool = nn.AdaptiveAvgPool1d(1)

            # Classifier head
            self.classifier = nn.Sequential(
                nn.Linear(in_channels, fc_hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(fc_hidden, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Parameters
            ----------
            x : torch.Tensor
                Shape ``(batch, n_features)`` or ``(batch, 1, n_features)``.

            Returns
            -------
            torch.Tensor
                Logits, shape ``(batch, n_classes)``.
            """
            if x.dim() == 2:
                x = x.unsqueeze(1)  # (batch, 1, n_features)

            x = self.conv_layers(x)       # (batch, last_filter, reduced_len)
            x = self.global_pool(x)       # (batch, last_filter, 1)
            x = x.squeeze(-1)             # (batch, last_filter)
            x = self.classifier(x)        # (batch, n_classes)
            return x

        def count_parameters(self) -> int:
            """Count total trainable parameters."""
            return sum(p.numel() for p in self.parameters() if p.requires_grad)


    # =========================================================================
    # SpectralSECNN — CNN with Squeeze-and-Excitation
    # =========================================================================

    class SpectralSECNN(nn.Module):
        """
        1-D CNN with Squeeze-and-Excitation blocks for spectral data.

        Architecture::

            [Conv1D → BatchNorm → ReLU → SE → MaxPool] × N
            → AdaptiveAvgPool → Flatten
            → FC → ReLU → Dropout → FC (logits)

        The SE blocks provide channel-wise attention that is
        extractable for interpretability analysis.

        Parameters
        ----------
        n_features : int
            Input spectrum length.
        n_classes : int
            Number of classes.
        filters : list of int
            Filters per conv layer.
        kernel_sizes : list of int
            Kernel sizes per conv layer.
        se_reduction : int
            SE block reduction ratio.
        dropout : float
            Dropout rate.
        fc_hidden : int
            Hidden units in penultimate FC.
        """

        def __init__(
            self,
            n_features: int,
            n_classes: int,
            filters: Optional[List[int]] = None,
            kernel_sizes: Optional[List[int]] = None,
            se_reduction: int = 16,
            dropout: float = 0.3,
            fc_hidden: int = 128,
            **kwargs,
        ):
            super().__init__()

            self.n_features = n_features
            self.n_classes = n_classes

            if filters is None:
                filters = [32, 64, 128]
            if kernel_sizes is None:
                kernel_sizes = [7, 5, 3]

            assert len(filters) == len(kernel_sizes)

            # Build conv + SE layers
            self.conv_blocks = nn.ModuleList()
            self.se_blocks = nn.ModuleList()

            in_channels = 1
            for f, k in zip(filters, kernel_sizes):
                padding = k // 2
                conv = nn.Sequential(
                    nn.Conv1d(in_channels, f, kernel_size=k, padding=padding),
                    nn.BatchNorm1d(f),
                    nn.ReLU(inplace=True),
                )
                se = SEBlock(f, reduction=se_reduction)
                pool = nn.MaxPool1d(kernel_size=2, stride=2)

                self.conv_blocks.append(nn.Sequential(conv, se, pool))
                self.se_blocks.append(se)
                in_channels = f

            self.global_pool = nn.AdaptiveAvgPool1d(1)

            self.classifier = nn.Sequential(
                nn.Linear(in_channels, fc_hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(fc_hidden, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Parameters
            ----------
            x : torch.Tensor
                Shape ``(batch, n_features)`` or ``(batch, 1, n_features)``.

            Returns
            -------
            torch.Tensor
                Logits, shape ``(batch, n_classes)``.
            """
            if x.dim() == 2:
                x = x.unsqueeze(1)

            for block in self.conv_blocks:
                x = block(x)

            x = self.global_pool(x)
            x = x.squeeze(-1)
            x = self.classifier(x)
            return x

        def get_se_attention_weights(self) -> List[Optional[np.ndarray]]:
            """
            Return attention weights from all SE blocks.

            Returns
            -------
            list of np.ndarray or None
                One array per SE block, shape ``(batch, channels)``.
            """
            return [se.get_attention_weights() for se in self.se_blocks]

        def count_parameters(self) -> int:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)


    # =========================================================================
    # DEEP LEARNING TRAINER
    # =========================================================================

    class DeepLearningTrainer:
        """
        High-level training loop for PyTorch spectral models.

        Features:
            - Early stopping
            - LR scheduling (ReduceOnPlateau, Cosine, Step)
            - Training history tracking
            - Best-model checkpointing (in memory)
            - predict / predict_proba for sklearn-like usage

        Parameters
        ----------
        model : nn.Module
            PyTorch model.
        config : Config, optional
            Project configuration.
        device : str, optional
            Device ('cuda' or 'cpu').  Auto-detected if None.
        epochs : int
            Maximum training epochs.
        batch_size : int
            Mini-batch size.
        learning_rate : float
            Initial learning rate.
        weight_decay : float
            L2 regularisation.
        patience : int
            Early stopping patience (epochs without improvement).
        optimizer_name : str
            'adam', 'adamw', or 'sgd'.
        scheduler_name : str
            'reduce_on_plateau', 'cosine', 'step', or 'none'.
        """

        def __init__(
            self,
            model: nn.Module,
            config: Optional['Config'] = None,
            device: Optional[str] = None,
            epochs: int = 100,
            batch_size: int = 32,
            learning_rate: float = 0.001,
            weight_decay: float = 1e-4,
            patience: int = 15,
            optimizer_name: str = 'adam',
            scheduler_name: str = 'reduce_on_plateau',
        ):
            # Device
            if device is None:
                if config is not None:
                    self.device = torch.device(config.DEVICE)
                else:
                    self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            else:
                self.device = torch.device(device)

            self.model = model.to(self.device)
            self.config = config
            self.epochs = epochs
            self.batch_size = batch_size
            self.learning_rate = learning_rate
            self.weight_decay = weight_decay
            self.patience = patience
            self.optimizer_name = optimizer_name
            self.scheduler_name = scheduler_name

            # Training state
            self.history: Dict[str, List[float]] = {
                'train_loss': [], 'val_loss': [],
                'train_f1': [], 'val_f1': [],
            }
            self.best_val_f1: float = 0.0
            self.best_model_state: Optional[Dict] = None
            self.best_epoch: int = 0
            self.total_train_time: float = 0.0
            self._n_classes: int = 0

        def fit(
            self,
            X_train: np.ndarray,
            y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None,
            class_weights: Optional[np.ndarray] = None,
        ) -> Dict[str, List[float]]:
            """
            Train the model.

            Parameters
            ----------
            X_train, y_train : np.ndarray
                Training data and integer labels.
            X_val, y_val : np.ndarray, optional
                Validation data.  If None, uses last 15% of training data.
            class_weights : np.ndarray, optional
                Per-class weights for the loss function.

            Returns
            -------
            dict
                Training history.
            """
            # Auto-split if no validation set
            if X_val is None or y_val is None:
                split = int(0.85 * len(X_train))
                indices = np.random.RandomState(42).permutation(len(X_train))
                train_idx, val_idx = indices[:split], indices[split:]
                X_val, y_val = X_train[val_idx], y_train[val_idx]
                X_train, y_train = X_train[train_idx], y_train[train_idx]

            self._n_classes = len(np.unique(np.concatenate([y_train, y_val])))

            # Build data loaders
            train_loader = self._make_loader(X_train, y_train, shuffle=True)
            val_loader = self._make_loader(X_val, y_val, shuffle=False)

            # Loss function
            if class_weights is not None:
                weight_tensor = torch.FloatTensor(class_weights).to(self.device)
                criterion = nn.CrossEntropyLoss(weight=weight_tensor)
            else:
                criterion = nn.CrossEntropyLoss()

            # Optimizer
            optimizer = self._make_optimizer()

            # Scheduler
            scheduler = self._make_scheduler(optimizer)

            # Training loop
            patience_counter = 0
            start_time = time.time()

            logger.info(
                "Training %s: %d epochs, batch=%d, lr=%.1e, device=%s",
                self.model.__class__.__name__, self.epochs,
                self.batch_size, self.learning_rate, self.device,
            )

            for epoch in range(1, self.epochs + 1):
                # Train
                train_loss, train_f1 = self._train_epoch(
                    train_loader, criterion, optimizer,
                )

                # Validate
                val_loss, val_f1 = self._eval_epoch(val_loader, criterion)

                # Record
                self.history['train_loss'].append(train_loss)
                self.history['val_loss'].append(val_loss)
                self.history['train_f1'].append(train_f1)
                self.history['val_f1'].append(val_f1)

                # Scheduler step
                if scheduler is not None:
                    if self.scheduler_name == 'reduce_on_plateau':
                        scheduler.step(val_loss)
                    else:
                        scheduler.step()

                # Check improvement
                if val_f1 > self.best_val_f1:
                    self.best_val_f1 = val_f1
                    self.best_epoch = epoch
                    self.best_model_state = copy.deepcopy(self.model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

                # Logging
                if epoch % max(1, self.epochs // 10) == 0 or epoch == 1:
                    current_lr = optimizer.param_groups[0]['lr']
                    logger.info(
                        "Epoch %3d/%d | train_loss=%.4f | val_loss=%.4f | "
                        "train_f1=%.4f | val_f1=%.4f | lr=%.1e | patience=%d/%d",
                        epoch, self.epochs, train_loss, val_loss,
                        train_f1, val_f1, current_lr,
                        patience_counter, self.patience,
                    )

                # Early stopping
                if patience_counter >= self.patience:
                    logger.info(
                        "Early stopping at epoch %d (best: epoch %d, val_f1=%.4f)",
                        epoch, self.best_epoch, self.best_val_f1,
                    )
                    break

            self.total_train_time = time.time() - start_time

            # Restore best model
            if self.best_model_state is not None:
                self.model.load_state_dict(self.best_model_state)
                logger.info(
                    "Restored best model from epoch %d (val_f1=%.4f)",
                    self.best_epoch, self.best_val_f1,
                )

            return self.history

        def predict(self, X: np.ndarray) -> np.ndarray:
            """Predict class labels."""
            proba = self.predict_proba(X)
            return np.argmax(proba, axis=1)

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            """Predict class probabilities."""
            self.model.eval()
            loader = self._make_loader(X, shuffle=False)
            all_probs = []

            with torch.no_grad():
                for batch in loader:
                    if isinstance(batch, (list, tuple)):
                        x_batch = batch[0].to(self.device)
                    else:
                        x_batch = batch.to(self.device)

                    logits = self.model(x_batch)
                    probs = F.softmax(logits, dim=1)
                    all_probs.append(probs.cpu().numpy())

            return np.concatenate(all_probs, axis=0)

        def score(self, X: np.ndarray, y: np.ndarray) -> float:
            """Return macro F1 on (X, y)."""
            from sklearn.metrics import f1_score
            preds = self.predict(X)
            return f1_score(y, preds, average='macro', zero_division=0)

        # ----- Internal training methods ---------------------------------

        def _train_epoch(
            self,
            loader: 'DataLoader',
            criterion: nn.Module,
            optimizer: torch.optim.Optimizer,
        ) -> Tuple[float, float]:
            """Train for one epoch.  Returns (loss, f1)."""
            self.model.train()
            total_loss = 0.0
            all_preds, all_labels = [], []

            for x_batch, y_batch in loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                logits = self.model(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                # Gradient clipping
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss += loss.item() * x_batch.size(0)
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y_batch.cpu().numpy())

            avg_loss = total_loss / len(loader.dataset)
            from sklearn.metrics import f1_score
            f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

            return avg_loss, f1

        def _eval_epoch(
            self,
            loader: 'DataLoader',
            criterion: nn.Module,
        ) -> Tuple[float, float]:
            """Evaluate for one epoch.  Returns (loss, f1)."""
            self.model.eval()
            total_loss = 0.0
            all_preds, all_labels = [], []

            with torch.no_grad():
                for x_batch, y_batch in loader:
                    x_batch = x_batch.to(self.device)
                    y_batch = y_batch.to(self.device)

                    logits = self.model(x_batch)
                    loss = criterion(logits, y_batch)

                    total_loss += loss.item() * x_batch.size(0)
                    preds = logits.argmax(dim=1).cpu().numpy()
                    all_preds.extend(preds)
                    all_labels.extend(y_batch.cpu().numpy())

            avg_loss = total_loss / len(loader.dataset)
            from sklearn.metrics import f1_score
            f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

            return avg_loss, f1

        # ----- Helper factories ------------------------------------------

        def _make_loader(
            self,
            X: np.ndarray,
            y: Optional[np.ndarray] = None,
            shuffle: bool = False,
        ) -> 'DataLoader':
            """Create a PyTorch DataLoader."""
            X_tensor = torch.FloatTensor(X)

            if y is not None:
                y_tensor = torch.LongTensor(y)
                dataset = TensorDataset(X_tensor, y_tensor)
            else:
                dataset = TensorDataset(X_tensor)

            return DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=shuffle,
                num_workers=0,
                pin_memory=(self.device.type == 'cuda'),
            )

        def _make_optimizer(self) -> torch.optim.Optimizer:
            """Create optimizer."""
            if self.optimizer_name == 'adam':
                return torch.optim.Adam(
                    self.model.parameters(),
                    lr=self.learning_rate,
                    weight_decay=self.weight_decay,
                )
            elif self.optimizer_name == 'adamw':
                return torch.optim.AdamW(
                    self.model.parameters(),
                    lr=self.learning_rate,
                    weight_decay=self.weight_decay,
                )
            elif self.optimizer_name == 'sgd':
                return torch.optim.SGD(
                    self.model.parameters(),
                    lr=self.learning_rate,
                    momentum=0.9,
                    weight_decay=self.weight_decay,
                )
            else:
                raise ValueError(f"Unknown optimizer: {self.optimizer_name}")

        def _make_scheduler(
            self,
            optimizer: torch.optim.Optimizer,
        ) -> Optional[Any]:
            """Create LR scheduler."""
            if self.scheduler_name == 'reduce_on_plateau':
                return torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode='min', factor=0.5,
                    patience=5, min_lr=1e-7,
                )
            elif self.scheduler_name == 'cosine':
                return torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=self.epochs, eta_min=1e-7,
                )
            elif self.scheduler_name == 'step':
                return torch.optim.lr_scheduler.StepLR(
                    optimizer, step_size=30, gamma=0.1,
                )
            elif self.scheduler_name in ('none', None):
                return None
            else:
                logger.warning("Unknown scheduler: %s", self.scheduler_name)
                return None

        def save_model(self, filepath: Union[str, Path]):
            """Save model state dict."""
            filepath = Path(filepath)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'model_class': self.model.__class__.__name__,
                'n_features': getattr(self.model, 'n_features', None),
                'n_classes': getattr(self.model, 'n_classes', None),
                'best_val_f1': self.best_val_f1,
                'best_epoch': self.best_epoch,
                'history': self.history,
            }, filepath)
            logger.info("Model saved to %s", filepath)

        def load_model(self, filepath: Union[str, Path]):
            """Load model state dict."""
            checkpoint = torch.load(filepath, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.best_val_f1 = checkpoint.get('best_val_f1', 0.0)
            self.best_epoch = checkpoint.get('best_epoch', 0)
            self.history = checkpoint.get('history', self.history)
            logger.info("Model loaded from %s", filepath)


# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================

def get_deep_learning_model(
    model_name: str,
    n_features: int,
    n_classes: int,
    config: Optional['Config'] = None,
    **override_params,
) -> nn.Module:
    """
    Create a deep learning model by name.

    Parameters
    ----------
    model_name : str
        'cnn_1d' or 'se_cnn'.
    n_features : int
        Input spectrum length.
    n_classes : int
        Number of output classes.
    config : Config, optional
        Project configuration.
    **override_params
        Override default parameters.

    Returns
    -------
    nn.Module
        PyTorch model.
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for deep learning models")

    # Get defaults
    try:
        params = get_default_params(model_name)
    except KeyError:
        params = {}

    params.update(override_params)

    # Remove training-specific params (not needed for model construction)
    training_keys = {
        'learning_rate', 'weight_decay', 'batch_size',
        'optimizer', 'scheduler', 'n_conv_layers',
    }
    model_params = {k: v for k, v in params.items() if k not in training_keys}

    if model_name == 'cnn_1d':
        model = CNN1D(n_features=n_features, n_classes=n_classes, **model_params)
    elif model_name == 'se_cnn':
        model = SpectralSECNN(n_features=n_features, n_classes=n_classes, **model_params)
    else:
        raise KeyError(f"Unknown DL model: '{model_name}'. Available: cnn_1d, se_cnn")

    logger.debug(
        "Created %s: %d params, features=%d, classes=%d",
        model_name, model.count_parameters(), n_features, n_classes,
    )
    return model


def list_deep_learning_models() -> List[str]:
    """Return available deep learning model names."""
    if not HAS_TORCH:
        return []
    return ['cnn_1d', 'se_cnn']


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing deep learning models...")
    print("=" * 60)

    if not HAS_TORCH:
        print("PyTorch not available — skipping")
        exit(0)

    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import f1_score, accuracy_score

    # Synthetic data
    np.random.seed(42)
    n_features = 500
    n_classes = 5

    X, y = make_classification(
        n_samples=400, n_features=n_features,
        n_informative=50, n_classes=n_classes,
        random_state=42,
    )
    X = X - X.min() + 0.1  # make positive (spectrum-like)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42,
    )

    print(f"Data: train={X_train.shape}, test={X_test.shape}")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    # --- Test CNN1D ---
    print("\n--- CNN1D ---")
    cnn = CNN1D(n_features=n_features, n_classes=n_classes, filters=[16, 32], kernel_sizes=[5, 3])
    print(f"  Parameters: {cnn.count_parameters():,}")

    # Forward pass
    x_tensor = torch.FloatTensor(X_train[:8])
    logits = cnn(x_tensor)
    assert logits.shape == (8, n_classes), f"Wrong shape: {logits.shape}"
    print(f"  Forward pass: input={x_tensor.shape} → output={logits.shape}")

    # Train
    trainer_cnn = DeepLearningTrainer(
        cnn, epochs=10, batch_size=32, learning_rate=0.001, patience=5,
    )
    history = trainer_cnn.fit(X_train, y_train, X_test, y_test)
    preds = trainer_cnn.predict(X_test)
    f1 = f1_score(y_test, preds, average='macro')
    print(f"  After 10 epochs: F1={f1:.4f}, best_epoch={trainer_cnn.best_epoch}")

    # --- Test SpectralSECNN ---
    print("\n--- SpectralSECNN ---")
    se_cnn = SpectralSECNN(
        n_features=n_features, n_classes=n_classes,
        filters=[16, 32], kernel_sizes=[5, 3], se_reduction=4,
    )
    print(f"  Parameters: {se_cnn.count_parameters():,}")

    logits = se_cnn(x_tensor)
    assert logits.shape == (8, n_classes)
    print(f"  Forward pass: input={x_tensor.shape} → output={logits.shape}")

    # Check SE attention weights
    att = se_cnn.get_se_attention_weights()
    print(f"  SE blocks: {len(att)}")
    for i, a in enumerate(att):
        if a is not None:
            print(f"    Block {i}: shape={a.shape}, mean={a.mean():.4f}")

    # Train
    trainer_se = DeepLearningTrainer(
        se_cnn, epochs=10, batch_size=32, learning_rate=0.001, patience=5,
    )
    history_se = trainer_se.fit(X_train, y_train, X_test, y_test)
    preds_se = trainer_se.predict(X_test)
    f1_se = f1_score(y_test, preds_se, average='macro')
    print(f"  After 10 epochs: F1={f1_se:.4f}")

    # Predict proba
    proba = trainer_se.predict_proba(X_test)
    assert proba.shape == (len(X_test), n_classes)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    print(f"  Proba shape: {proba.shape}, row sums: {proba.sum(axis=1).mean():.6f}")

    # --- Test factory ---
    print("\n--- Factory ---")
    for name in list_deep_learning_models():
        model = get_deep_learning_model(name, n_features=n_features, n_classes=n_classes)
        print(f"  ✓ {name:10s}: {model.count_parameters():,} params")

    # --- Test save/load ---
    print("\n--- Save/Load ---")
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / 'test_model.pt'
        trainer_se.save_model(save_path)
        assert save_path.exists()
        print(f"  Saved: {save_path.stat().st_size:,} bytes")

        # Load into new trainer
        new_model = SpectralSECNN(
            n_features=n_features, n_classes=n_classes,
            filters=[16, 32], kernel_sizes=[5, 3], se_reduction=4,
        )
        new_trainer = DeepLearningTrainer(new_model)
        new_trainer.load_model(save_path)

        new_preds = new_trainer.predict(X_test)
        assert np.array_equal(preds_se, new_preds), "Predictions differ after load"
        print(f"  ✓ Load verified — predictions match")

    # History check
    print("\n--- Training History ---")
    for key, vals in history_se.items():
        print(f"  {key}: {len(vals)} values, last={vals[-1]:.4f}")

    print("\n✅ All deep learning model tests passed!")