#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Traditional Model Tuner
=========================

Optuna-based hyperparameter optimisation for sklearn-compatible
classifiers (Random Forest, SVM, XGBoost, LightGBM, Decision Tree).

Evaluation is performed via stratified K-fold cross-validation
on the training set (inner loop of nested CV), or via a fixed
train/val holdout when validation data is provided.

Usage:
------
    >>> from microplastic_ftir.tuning.traditional_tuner import TraditionalTuner
    >>>
    >>> tuner = TraditionalTuner(config)
    >>>
    >>> # Single model
    >>> result = tuner.tune('random_forest', X_train, y_train, X_val, y_val)
    >>>
    >>> # All traditional models
    >>> results = tuner.tune_all(X_train, y_train, X_val, y_val)
"""

import time
import warnings
from typing import Any, Dict, List, Optional, Union
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score

from microplastic_ftir.models.hyperparameter_spaces import (
    get_search_space,
    get_default_params,
)
from microplastic_ftir.models.traditional import (
    get_traditional_model,
    list_traditional_models,
    TraditionalModelWrapper,
)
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

# Optuna
try:
    import optuna
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


# =============================================================================
# TRADITIONAL TUNER
# =============================================================================

class TraditionalTuner:
    """
    Hyperparameter tuner for traditional ML models.

    Parameters
    ----------
    config : Config, optional
        Project configuration.
    n_trials : int
        Number of Optuna trials per model.
    timeout : int
        Maximum time in seconds per model.
    n_cv_splits : int
        Stratified K-fold splits for evaluation (used when no val set).
    metric : str
        Metric to optimise.  Currently supports 'macro_f1'.
    n_jobs_model : int
        Parallel jobs for the model itself.
    n_jobs_cv : int
        Parallel jobs for cross-validation.
    patience : int
        Early stop tuning if no improvement for this many trials.
    output_dir : Path, optional
        Directory for saving tuning results.
    """

    def __init__(
        self,
        config: Optional['Config'] = None,
        n_trials: int = 100,
        timeout: int = 3600,
        n_cv_splits: int = 5,
        metric: str = 'macro_f1',
        n_jobs_model: int = -1,
        n_jobs_cv: int = 1,
        patience: int = 30,
        output_dir: Optional[Union[str, Path]] = None,
    ):
        if not HAS_OPTUNA:
            raise ImportError("Optuna is required. pip install optuna")

        self.config = config
        self.n_trials = n_trials
        self.timeout = timeout
        self.n_cv_splits = n_cv_splits
        self.metric = metric
        self.n_jobs_model = n_jobs_model
        self.n_jobs_cv = n_jobs_cv
        self.patience = patience

        if output_dir is not None:
            self.output_dir = Path(output_dir)
        elif config is not None:
            self.output_dir = config.RESULTS_DIR / 'tuning' / 'traditional'
        else:
            self.output_dir = Path('results/tuning/traditional')

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def tune(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> TuningResult:
        """
        Tune a single traditional model.

        Parameters
        ----------
        model_name : str
            Model identifier (e.g. 'random_forest').
        X_train, y_train : np.ndarray
            Training data.
        X_val, y_val : np.ndarray, optional
            Validation data.  If None, uses K-fold CV on training data.

        Returns
        -------
        TuningResult
        """
        log_stage_header(
            logger, f'tune_{model_name}',
            f'Tuning {model_name} ({self.n_trials} trials)',
        )

        use_cv = X_val is None or y_val is None
        space_fn = get_search_space(model_name)

        # Objective
        def objective(trial: optuna.Trial) -> float:
            params = space_fn(trial)

            # Force n_jobs for models that support it
            if 'n_jobs' in params:
                params['n_jobs'] = self.n_jobs_model

            try:
                model = get_traditional_model(model_name, **params)

                if use_cv:
                    score = self._evaluate_cv(model, X_train, y_train)
                else:
                    score = self._evaluate_holdout(
                        model, X_train, y_train, X_val, y_val,
                    )

                return score

            except Exception as e:
                logger.debug("Trial %d failed: %s", trial.number, e)
                return 0.0

        # Create study
        study = create_study(
            study_name=f'tune_{model_name}',
            direction='maximize',
        )

        # Callback
        callback = TuningCallback(
            n_trials=self.n_trials,
            patience=self.patience,
        )

        # Run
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

        # Re-train best model on full training data
        best_model = self._retrain_best(model_name, best_params, X_train, y_train)

        # Validate best model
        if not use_cv and X_val is not None:
            val_score = self._score_model(best_model, X_val, y_val)
            log_metric(logger, 'best_val_f1', val_score, context=model_name)
        else:
            val_score = best_score

        result = TuningResult(
            model_name=model_name,
            best_params=best_params,
            best_score=best_score,
            best_model=best_model,
            study=study,
            all_trials=extract_trials_summary(study),
            total_time_s=total_time,
            n_trials=n_completed,
            n_pruned=n_pruned,
            metadata={
                'evaluation_mode': 'cv' if use_cv else 'holdout',
                'n_cv_splits': self.n_cv_splits if use_cv else None,
                'X_train_shape': list(X_train.shape),
                'n_classes': len(np.unique(y_train)),
                'val_score': val_score,
            },
        )

        log_metric(logger, 'best_score', best_score, context=f'{model_name} tuning')
        logger.info(
            "Tuning %s complete: best=%.6f, %d trials in %.1fs",
            model_name, best_score, n_completed, total_time,
        )

        # Save
        self._save_result(result)

        return result

    def tune_all(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        models: Optional[List[str]] = None,
    ) -> Dict[str, TuningResult]:
        """
        Tune all traditional models.

        Parameters
        ----------
        X_train, y_train : np.ndarray
            Training data.
        X_val, y_val : np.ndarray, optional
            Validation data.
        models : list of str, optional
            Subset of models to tune.  If None, tunes all available.

        Returns
        -------
        dict
            {model_name: TuningResult}
        """
        if models is None:
            models = list_traditional_models()

        results: Dict[str, TuningResult] = {}

        with LogTimer(logger, "Total traditional tuning"):
            for model_name in models:
                try:
                    result = self.tune(
                        model_name, X_train, y_train, X_val, y_val,
                    )
                    results[model_name] = result
                except Exception as e:
                    logger.error("Failed to tune %s: %s", model_name, e)

        # Summary
        if results:
            logger.info("\n--- Traditional Tuning Summary ---")
            for name, res in sorted(results.items(), key=lambda x: -x[1].best_score):
                logger.info(
                    "  %-20s: F1=%.6f (%d trials, %.0fs)",
                    name, res.best_score, res.n_trials, res.total_time_s,
                )

            best_name = max(results, key=lambda k: results[k].best_score)
            logger.info("  Best overall: %s (%.6f)", best_name, results[best_name].best_score)

        return results

    # =========================================================================
    # EVALUATION METHODS
    # =========================================================================

    def _evaluate_cv(
        self,
        model: TraditionalModelWrapper,
        X: np.ndarray,
        y: np.ndarray,
    ) -> float:
        """Evaluate via stratified K-fold CV, return mean macro-F1."""
        skf = StratifiedKFold(
            n_splits=self.n_cv_splits,
            shuffle=True,
            random_state=42,
        )

        scores = []
        for train_idx, val_idx in skf.split(X, y):
            X_tr, X_va = X[train_idx], X[val_idx]
            y_tr, y_va = y[train_idx], y[val_idx]

            # Clone model (need fresh instance per fold)
            from sklearn.base import clone
            fold_model = TraditionalModelWrapper(
                model=clone(model.model),
                model_name=model.model_name,
                params=model.params,
            )
            fold_model.fit(X_tr, y_tr)
            score = self._score_model(fold_model, X_va, y_va)
            scores.append(score)

        return float(np.mean(scores))

    def _evaluate_holdout(
        self,
        model: TraditionalModelWrapper,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> float:
        """Evaluate on a fixed holdout set."""
        model.fit(X_train, y_train)
        return self._score_model(model, X_val, y_val)

    def _score_model(
        self,
        model: TraditionalModelWrapper,
        X: np.ndarray,
        y: np.ndarray,
    ) -> float:
        """Compute macro F1."""
        preds = model.predict(X)
        return f1_score(y, preds, average='macro', zero_division=0)

    # =========================================================================
    # RE-TRAIN BEST
    # =========================================================================

    def _retrain_best(
        self,
        model_name: str,
        best_params: Dict[str, Any],
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> TraditionalModelWrapper:
        """Re-train the best model on full training data."""
        # Filter to valid model params
        if 'n_jobs' not in best_params:
            best_params['n_jobs'] = self.n_jobs_model

        model = get_traditional_model(model_name, **best_params)
        model.fit(X_train, y_train)

        logger.debug(
            "Re-trained best %s on full training data (%d samples)",
            model_name, len(X_train),
        )
        return model

    # =========================================================================
    # SAVE
    # =========================================================================

    def _save_result(self, result: TuningResult):
        """Save tuning result to disk."""
        out_dir = self.output_dir / result.model_name
        out_dir.mkdir(parents=True, exist_ok=True)

        # JSON summary
        save_json(result.to_dict(), out_dir / 'tuning_result.json')

        # Full result pickle
        save_pickle(result, out_dir / 'tuning_result.pkl')

        # Best model pickle
        if result.best_model is not None:
            save_pickle(result.best_model, out_dir / 'best_model.pkl')

        logger.debug("Tuning result saved: %s", out_dir)


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing TraditionalTuner...")
    print("=" * 60)

    if not HAS_OPTUNA:
        print("Optuna not installed — skipping")
        exit(0)

    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    # Synthetic data
    X, y = make_classification(
        n_samples=300, n_features=100, n_informative=30,
        n_classes=5, random_state=42,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42,
    )
    print(f"Data: train={X_train.shape}, val={X_val.shape}")

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        tuner = TraditionalTuner(
            n_trials=5,       # very few for testing
            timeout=60,
            n_cv_splits=3,
            patience=10,
            output_dir=tmpdir,
        )

        # Test single model tuning
        print("\n--- Tuning Random Forest (5 trials) ---")
        result = tuner.tune('random_forest', X_train, y_train, X_val, y_val)
        result.print_summary()

        assert result.best_score > 0
        assert result.best_model is not None
        assert result.best_model.is_fitted
        print(f"  ✓ Best model fitted, score={result.best_score:.4f}")

        # Verify predictions work
        preds = result.best_model.predict(X_val)
        assert len(preds) == len(y_val)
        print(f"  ✓ Predictions shape: {preds.shape}")

        # Test CV mode (no val set)
        print("\n--- Tuning SVM (CV mode, 3 trials) ---")
        tuner_cv = TraditionalTuner(
            n_trials=3, timeout=30, n_cv_splits=3,
            patience=10, output_dir=tmpdir,
        )
        result_cv = tuner_cv.tune('svm_rbf', X_train, y_train)
        print(f"  ✓ CV mode: score={result_cv.best_score:.4f}")

        # Test tune_all with subset
        print("\n--- Tuning All (2 trials each) ---")
        tuner_all = TraditionalTuner(
            n_trials=2, timeout=30, n_cv_splits=3,
            patience=10, output_dir=tmpdir,
        )
        all_results = tuner_all.tune_all(
            X_train, y_train, X_val, y_val,
            models=['random_forest', 'decision_tree'],
        )
        print(f"  ✓ Tuned {len(all_results)} models")
        for name, res in all_results.items():
            print(f"    {name}: {res.best_score:.4f}")

    print("\n✅ All TraditionalTuner tests passed!")