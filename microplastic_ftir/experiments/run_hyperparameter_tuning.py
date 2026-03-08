#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run Hyperparameter Tuning for all models."""

from typing import Any, Dict, List, Optional

from microplastic_ftir.utils.logging_utils import get_logger, log_stage_header
from microplastic_ftir.tuning.traditional_tuner import TraditionalTuner
from microplastic_ftir.tuning.deep_learning_tuner import DeepLearningTuner

logger = get_logger(__name__)


def run_hyperparameter_tuning(
    config: 'Config',
    session: 'SessionManager',
    split_result: 'SplitResult',
    preprocessing_pipeline: Optional['PreprocessingPipeline'] = None,
    traditional_models: Optional[List[str]] = None,
    dl_models: Optional[List[str]] = None,
    n_trials_traditional: int = 100,
    n_trials_dl: int = 50,
) -> Dict[str, Any]:
    """
    Run hyperparameter tuning for traditional and DL models.

    Parameters
    ----------
    config : Config
    session : SessionManager
    split_result : SplitResult
    preprocessing_pipeline : PreprocessingPipeline, optional
    traditional_models : list of str, optional
    dl_models : list of str, optional
    n_trials_traditional, n_trials_dl : int

    Returns
    -------
    dict
        {'traditional': {model: TuningResult},
         'deep_learning': {model: TuningResult}}
    """
    # Preprocess
    X_train = split_result.train.X.copy()
    y_train = split_result.train.y.copy()
    X_val = split_result.val.X.copy() if split_result.val else None
    y_val = split_result.val.y.copy() if split_result.val else None

    if preprocessing_pipeline is not None:
        X_train = preprocessing_pipeline.fit_transform(X_train)
        if X_val is not None:
            X_val = preprocessing_pipeline.transform(X_val)

    results = {'traditional': {}, 'deep_learning': {}}

    # --- Traditional models ---
    with session.stage('hyperparameter_tuning_traditional') as stage:
        if stage.is_completed:
            logger.info("Loading cached traditional tuning results")
            results['traditional'] = stage.load('traditional_tuning')
        else:
            try:
                tuner = TraditionalTuner(
                    config=config,
                    n_trials=n_trials_traditional,
                    timeout=config.experiment.tuning_timeout,
                    n_cv_splits=config.experiment.n_inner_splits,
                )

                trad_results = tuner.tune_all(
                    X_train, y_train, X_val, y_val,
                    models=traditional_models,
                )
                results['traditional'] = trad_results

                stage.save('traditional_tuning', trad_results)
                stage.complete({
                    'n_models': len(trad_results),
                    'best_scores': {k: v.best_score for k, v in trad_results.items()},
                })
            except Exception as e:
                logger.error("Traditional tuning failed: %s", e)
                stage.complete({'error': str(e)})

    # --- Deep learning models ---
    with session.stage('hyperparameter_tuning_deep_learning') as stage:
        if stage.is_completed:
            logger.info("Loading cached DL tuning results")
            results['deep_learning'] = stage.load('dl_tuning')
        else:
            try:
                tuner = DeepLearningTuner(
                    config=config,
                    n_trials=n_trials_dl,
                    timeout=config.experiment.tuning_timeout,
                    max_epochs=config.model.dl_epochs,
                    patience=config.model.dl_patience,
                )

                n_features = X_train.shape[1]
                n_classes = split_result.n_classes

                dl_results = tuner.tune_all(
                    X_train, y_train, X_val, y_val,
                    n_features=n_features,
                    n_classes=n_classes,
                    models=dl_models,
                )
                results['deep_learning'] = dl_results

                stage.save('dl_tuning', dl_results)
                stage.complete({
                    'n_models': len(dl_results),
                    'best_scores': {k: v.best_score for k, v in dl_results.items()},
                })
            except Exception as e:
                logger.error("DL tuning failed: %s", e)
                stage.complete({'error': str(e)})

    return results