#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Deep Learning Model Tuner
===========================

Optuna-based hyperparameter optimisation for PyTorch spectral models
(CNN1D, SpectralSECNN).

Each trial:
    1. Samples architecture + training hyperparameters from the search space
    2. Builds the model
    3. Trains with early stopping
    4. Reports intermediate validation F1 to Optuna for pruning
    5. Returns final validation F1

After tuning, the best model is re-trained on the full training set.

Usage:
------
    >>> from microplastic_ftir.tuning.deep_learning_tuner import DeepLearningTuner
    >>>
    >>> tuner = DeepLearningTuner(config)
    >>> result = tuner.tune(
    ...     'se_cnn', X_train, y_train, X_val, y_val,
    ...     n_features=1800, n_classes=12,
    ... )
    >>> print(result.best_params)
"""

import time
import copy
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np

from microplastic_ftir.models.hyperparameter_spaces import get_search_space
from microplastic_ftir.tuning.tuning_utils import (
    create_study,
    TuningResult,
    TuningCallback,
    extract_trials_summary,
)
from microplastic_ftir.utils.logging_utils import (
    get_logger,
    log_stage_header,
    log_metric,
    LogTimer,
)
from microplastic_ftir.utils.checkpoint import save_json, save_pickle

logger = get_logger(__name__)

# PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# Optuna
try:
    import optuna
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

# sklearn metric
from sklearn.metrics import f1_score


# =============================================================================
# DEEP LEARNING TUNER
# =============================================================================

class DeepLearningTuner:
    """
    Hyperparameter tuner for PyTorch spectral models.

    Parameters
    ----------
    config : Config, optional
        Project configuration.
    n_trials : int
        Number of Optuna trials.
    timeout : int
        Maximum time per model in seconds.
    max_epochs : int
        Maximum training epochs per trial.
    patience : int
        Early-stopping patience (training level).
    tuning_patience : int
        Optuna-level patience (stop if no improvement for N trials).
    device : str, optional
        'cuda' or 'cpu'.  Auto-detected if None.
    output_dir : Path, optional
        Directory for saving results.
    """

    def __init__(
        self,
        config: Optional['Config'] = None,
        n_trials: int = 50,
        timeout: int = 7200,
        max_epochs: int = 50,
        patience: int = 10,
        tuning_patience: int = 20,
        device: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ):
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for deep learning tuning")
        if not HAS_OPTUNA:
            raise ImportError("Optuna is required for tuning")

        self.config = config
        self.n_trials = n_trials
        self.timeout = timeout
        self.max_epochs = max_epochs
        self.patience = patience
        self.tuning_patience = tuning_patience

        # Device
        if device is not None:
            self.device = torch.device(device)
        elif config is not None:
            self.device = torch.device(config.DEVICE)
        else:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Output
        if output_dir is not None:
            self.output_dir = Path(output_dir)
        elif config is not None:
            self.output_dir = config.RESULTS_DIR / 'tuning' / 'deep_learning'
        else:
            self.output_dir = Path('results/tuning/deep_learning')

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def tune(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_features: Optional[int] = None,
        n_classes: Optional[int] = None,
        class_weights: Optional[np.ndarray] = None,
    ) -> TuningResult:
        """
        Tune a deep learning model.

        Parameters
        ----------
        model_name : str
            'cnn_1d' or 'se_cnn'.
        X_train, y_train : np.ndarray
            Training data.
        X_val, y_val : np.ndarray
            Validation data (required for DL tuning).
        n_features : int, optional
            Input length.  Inferred from X_train if None.
        n_classes : int, optional
            Number of classes.  Inferred from y if None.
        class_weights : np.ndarray, optional
            Per-class weights for loss function.

        Returns
        -------
        TuningResult
        """
        log_stage_header(
            logger, f'tune_{model_name}',
            f'Tuning {model_name} ({self.n_trials} trials, device={self.device})',
        )

        if n_features is None:
            n_features = X_train.shape[1]
        if n_classes is None:
            n_classes = len(np.unique(np.concatenate([y_train, y_val])))

        space_fn = get_search_space(model_name)

        # Compute class weights if not provided
        if class_weights is None:
            class_weights = self._compute_class_weights(y_train, n_classes)

        # Objective
        def objective(trial: optuna.Trial) -> float:
            params = space_fn(trial)

            try:
                score = self._train_and_evaluate(
                    trial=trial,
                    model_name=model_name,
                    params=params,
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    n_features=n_features,
                    n_classes=n_classes,
                    class_weights=class_weights,
                )
                return score

            except optuna.TrialPruned:
                raise
            except Exception as e:
                logger.debug("Trial %d failed: %s", trial.number, e)
                return 0.0

        # Study
        study = create_study(
            study_name=f'tune_{model_name}',
            direction='maximize',
        )

        callback = TuningCallback(
            n_trials=self.n_trials,
            patience=self.tuning_patience,
        )

        start_time = time.time()

        study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            callbacks=[callback],
            show_progress_bar=False,
        )

        total_time = time.time() - start_time

        # Extract results
        best_params = study.best_params
        best_score = study.best_value

        n_completed = len([
            t for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
        ])
        n_pruned = len([
            t for t in study.trials
            if t.state == optuna.trial.TrialState.PRUNED
        ])

        # Re-train best model
        best_model, best_trainer = self._retrain_best(
            model_name=model_name,
            best_trial=study.best_trial,
            space_fn=space_fn,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            n_features=n_features,
            n_classes=n_classes,
            class_weights=class_weights,
        )

        # Final validation score
        final_val_score = best_trainer.score(X_val, y_val)
        log_metric(logger, 'final_val_f1', final_val_score, context=model_name)

        result = TuningResult(
            model_name=model_name,
            best_params=best_params,
            best_score=best_score,
            best_model=best_trainer,  # DeepLearningTrainer with fitted model
            study=study,
            all_trials=extract_trials_summary(study),
            total_time_s=total_time,
            n_trials=n_completed,
            n_pruned=n_pruned,
            metadata={
                'n_features': n_features,
                'n_classes': n_classes,
                'device': str(self.device),
                'max_epochs': self.max_epochs,
                'final_val_score': final_val_score,
                'model_params': best_model.count_parameters(),
            },
        )

        logger.info(
            "DL tuning %s complete: best=%.6f, final=%.6f, "
            "%d trials (%d pruned) in %.1fs",
            model_name, best_score, final_val_score,
            n_completed, n_pruned, total_time,
        )

        self._save_result(result, best_trainer)
        return result

    def tune_all(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_features: Optional[int] = None,
        n_classes: Optional[int] = None,
        models: Optional[List[str]] = None,
    ) -> Dict[str, TuningResult]:
        """
        Tune all deep learning models.

        Parameters
        ----------
        X_train, y_train, X_val, y_val : np.ndarray
            Data.
        n_features, n_classes : int, optional
            Inferred if None.
        models : list of str, optional
            Subset of models.

        Returns
        -------
        dict
            {model_name: TuningResult}
        """
        from microplastic_ftir.models.deep_learning import list_deep_learning_models

        if models is None:
            models = list_deep_learning_models()

        results: Dict[str, TuningResult] = {}

        with LogTimer(logger, "Total DL tuning"):
            for model_name in models:
                try:
                    result = self.tune(
                        model_name, X_train, y_train, X_val, y_val,
                        n_features=n_features, n_classes=n_classes,
                    )
                    results[model_name] = result
                except Exception as e:
                    logger.error("Failed to tune %s: %s", model_name, e)

        return results

    # =========================================================================
    # TRAINING & EVALUATION (per trial)
    # =========================================================================

    def _train_and_evaluate(
        self,
        trial: 'optuna.Trial',
        model_name: str,
        params: Dict[str, Any],
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_features: int,
        n_classes: int,
        class_weights: np.ndarray,
    ) -> float:
        """
        Build, train, and evaluate a model for one Optuna trial.

        Reports intermediate F1 values to Optuna for pruning.
        """
        from microplastic_ftir.models.deep_learning import get_deep_learning_model

        # Build model
        model = get_deep_learning_model(
            model_name, n_features=n_features, n_classes=n_classes,
            **{k: v for k, v in params.items()
               if k not in ('learning_rate', 'weight_decay', 'batch_size',
                            'optimizer', 'scheduler', 'n_conv_layers')},
        )
        model = model.to(self.device)

        # Training params
        batch_size = params.get('batch_size', 32)
        lr = params.get('learning_rate', 0.001)
        wd = params.get('weight_decay', 1e-4)
        opt_name = params.get('optimizer', 'adam')
        sched_name = params.get('scheduler', 'reduce_on_plateau')

        # Data loaders
        train_loader = self._make_loader(X_train, y_train, batch_size, shuffle=True)
        val_loader = self._make_loader(X_val, y_val, batch_size, shuffle=False)

        # Loss
        weight_tensor = torch.FloatTensor(class_weights).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)

        # Optimizer
        optimizer = self._make_optimizer(model, opt_name, lr, wd)

        # Scheduler
        scheduler = self._make_scheduler(optimizer, sched_name)

        # Training loop with pruning
        best_val_f1 = 0.0
        patience_counter = 0

        for epoch in range(1, self.max_epochs + 1):
            # Train one epoch
            model.train()
            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                logits = model(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            # Validate
            val_f1 = self._validate(model, val_loader)

            # Scheduler step
            if scheduler is not None:
                if sched_name == 'reduce_on_plateau':
                    scheduler.step(1.0 - val_f1)  # minimise 1-F1
                else:
                    scheduler.step()

            # Track best
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
            else:
                patience_counter += 1

            # Report to Optuna for pruning
            trial.report(val_f1, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

            # Early stopping
            if patience_counter >= self.patience:
                break

        return best_val_f1

    def _validate(
        self,
        model: nn.Module,
        loader: DataLoader,
    ) -> float:
        """Compute macro F1 on a validation loader."""
        model.eval()
        all_preds, all_labels = [], []

        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(self.device)
                logits = model(x_batch)
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y_batch.numpy())

        return f1_score(all_labels, all_preds, average='macro', zero_division=0)

    # =========================================================================
    # RE-TRAIN BEST
    # =========================================================================

    def _retrain_best(
        self,
        model_name: str,
        best_trial: 'optuna.trial.FrozenTrial',
        space_fn,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_features: int,
        n_classes: int,
        class_weights: np.ndarray,
    ) -> Tuple[nn.Module, Any]:
        """
        Re-train the best model with more epochs and full early stopping.

        Returns (model, trainer).
        """
        from microplastic_ftir.models.deep_learning import (
            get_deep_learning_model,
            DeepLearningTrainer,
        )

        params = best_trial.params

        # Reconstruct model params
        # Need to rebuild filters/kernel_sizes lists from individual trial params
        model_params = {}
        if 'n_conv_layers' in params:
            n_layers = params['n_conv_layers']
            filters = [params.get(f'filters_{i}', 64) for i in range(n_layers)]
            kernel_sizes = [params.get(f'kernel_size_{i}', 5) for i in range(n_layers)]
            model_params['filters'] = filters
            model_params['kernel_sizes'] = kernel_sizes

        for key in ('se_reduction', 'dropout', 'fc_hidden'):
            if key in params:
                model_params[key] = params[key]

        model = get_deep_learning_model(
            model_name, n_features=n_features, n_classes=n_classes,
            **model_params,
        )

        # Training params
        retrain_epochs = min(self.max_epochs * 2, 200)

        trainer = DeepLearningTrainer(
            model=model,
            config=self.config,
            device=str(self.device),
            epochs=retrain_epochs,
            batch_size=params.get('batch_size', 32),
            learning_rate=params.get('learning_rate', 0.001),
            weight_decay=params.get('weight_decay', 1e-4),
            patience=self.patience * 2,
            optimizer_name=params.get('optimizer', 'adam'),
            scheduler_name=params.get('scheduler', 'reduce_on_plateau'),
        )

        logger.info(
            "Re-training best %s: %d params, %d epochs max",
            model_name, model.count_parameters(), retrain_epochs,
        )

        trainer.fit(
            X_train, y_train, X_val, y_val,
            class_weights=class_weights,
        )

        return model, trainer

    # =========================================================================
    # HELPERS
    # =========================================================================

    def _make_loader(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        batch_size: int = 32,
        shuffle: bool = False,
    ) -> DataLoader:
        """Create a PyTorch DataLoader."""
        X_tensor = torch.FloatTensor(X)
        if y is not None:
            y_tensor = torch.LongTensor(y)
            dataset = TensorDataset(X_tensor, y_tensor)
        else:
            dataset = TensorDataset(X_tensor)

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=(self.device.type == 'cuda'),
        )

    def _make_optimizer(
        self,
        model: nn.Module,
        name: str,
        lr: float,
        weight_decay: float,
    ) -> torch.optim.Optimizer:
        """Create optimizer."""
        if name == 'adam':
            return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif name == 'adamw':
            return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif name == 'sgd':
            return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
        else:
            return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    def _make_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        name: str,
    ) -> Optional[Any]:
        """Create LR scheduler."""
        if name == 'reduce_on_plateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-7,
            )
        elif name == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.max_epochs, eta_min=1e-7,
            )
        elif name in ('none', None):
            return None
        else:
            return None

    @staticmethod
    def _compute_class_weights(
        y: np.ndarray,
        n_classes: int,
    ) -> np.ndarray:
        """Compute balanced class weights."""
        counts = np.bincount(y, minlength=n_classes).astype(np.float64)
        counts = np.maximum(counts, 1.0)  # avoid division by zero
        weights = len(y) / (n_classes * counts)
        # Normalise so mean weight = 1
        weights = weights / weights.mean()
        return weights

    # =========================================================================
    # SAVE
    # =========================================================================

    def _save_result(self, result: TuningResult, trainer: Any = None):
        """Save tuning result and best model."""
        out_dir = self.output_dir / result.model_name
        out_dir.mkdir(parents=True, exist_ok=True)

        save_json(result.to_dict(), out_dir / 'tuning_result.json')
        save_pickle(result, out_dir / 'tuning_result.pkl')

        if trainer is not None:
            try:
                trainer.save_model(out_dir / 'best_model.pt')
            except Exception as e:
                logger.warning("Failed to save model: %s", e)

        logger.debug("DL tuning result saved: %s", out_dir)


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing DeepLearningTuner...")
    print("=" * 60)

    if not HAS_TORCH:
        print("PyTorch not installed — skipping")
        exit(0)
    if not HAS_OPTUNA:
        print("Optuna not installed — skipping")
        exit(0)

    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    # Synthetic data
    np.random.seed(42)
    n_features = 200
    n_classes = 5

    X, y = make_classification(
        n_samples=300, n_features=n_features,
        n_informative=30, n_classes=n_classes,
        random_state=42,
    )
    X = X - X.min() + 0.1

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42,
    )
    print(f"Data: train={X_train.shape}, val={X_val.shape}")
    print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        tuner = DeepLearningTuner(
            n_trials=3,          # minimal for testing
            timeout=120,
            max_epochs=5,        # very few for testing
            patience=3,
            tuning_patience=5,
            output_dir=tmpdir,
        )

        # Test CNN1D
        print("\n--- Tuning CNN1D (3 trials, 5 epochs) ---")
        result_cnn = tuner.tune(
            'cnn_1d', X_train, y_train, X_val, y_val,
            n_features=n_features, n_classes=n_classes,
        )
        result_cnn.print_summary()

        assert result_cnn.best_score > 0
        assert result_cnn.best_model is not None
        print(f"  ✓ CNN1D tuned: best={result_cnn.best_score:.4f}")

        # Test predictions
        trainer = result_cnn.best_model
        preds = trainer.predict(X_val)
        assert len(preds) == len(y_val)
        proba = trainer.predict_proba(X_val)
        assert proba.shape == (len(y_val), n_classes)
        print(f"  ✓ Predictions OK: {preds.shape}, proba={proba.shape}")

        # Test SE-CNN
        print("\n--- Tuning SE-CNN (3 trials, 5 epochs) ---")
        result_se = tuner.tune(
            'se_cnn', X_train, y_train, X_val, y_val,
            n_features=n_features, n_classes=n_classes,
        )
        print(f"  ✓ SE-CNN tuned: best={result_se.best_score:.4f}")

        # Test tune_all
        print("\n--- Tune All (2 trials each) ---")
        tuner_all = DeepLearningTuner(
            n_trials=2, timeout=60, max_epochs=3,
            patience=2, tuning_patience=5, output_dir=tmpdir,
        )
        all_results = tuner_all.tune_all(
            X_train, y_train, X_val, y_val,
            n_features=n_features, n_classes=n_classes,
        )
        print(f"  ✓ Tuned {len(all_results)} DL models")
        for name, res in all_results.items():
            print(f"    {name}: {res.best_score:.4f} ({res.n_trials} trials, {res.n_pruned} pruned)")

        # Verify class weights
        cw = DeepLearningTuner._compute_class_weights(y_train, n_classes)
        assert len(cw) == n_classes
        assert abs(cw.mean() - 1.0) < 0.1
        print(f"\n  ✓ Class weights: {np.round(cw, 3)}")

    print("\n✅ All DeepLearningTuner tests passed!")