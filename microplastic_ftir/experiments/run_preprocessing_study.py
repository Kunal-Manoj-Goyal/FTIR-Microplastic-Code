#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run Preprocessing Ablation Study (Hypothesis H2)."""

from typing import Any, Dict, Optional
from microplastic_ftir.utils.logging_utils import get_logger, log_stage_header
from microplastic_ftir.preprocessing.ablation_study import AblationStudy

logger = get_logger(__name__)


def run_preprocessing_study(
    config: 'Config',
    session: 'SessionManager',
    split_result: 'SplitResult',
    use_predefined_only: bool = False,
) -> 'AblationResult':
    """
    Run the preprocessing ablation study.

    Parameters
    ----------
    config : Config
    session : SessionManager
    split_result : SplitResult
        Stratified split with train/val/test.
    use_predefined_only : bool
        Only test predefined pipelines (faster).

    Returns
    -------
    AblationResult
    """
    with session.stage('preprocessing_ablation') as stage:
        if stage.is_completed:
            logger.info("Loading cached preprocessing ablation result")
            return stage.load('ablation_result')

        study = AblationStudy(
            config=config,
            n_cv_splits=config.experiment.n_inner_splits,
            n_bootstrap=config.experiment.n_bootstrap_samples,
            confidence_level=config.experiment.confidence_level,
            max_pipeline_depth=config.preprocessing.max_pipeline_depth,
            use_predefined_only=use_predefined_only,
        )

        result = study.run(
            X_train=split_result.train.X,
            y_train=split_result.train.y,
            X_val=split_result.val.X if split_result.val else None,
            y_val=split_result.val.y if split_result.val else None,
        )

        stage.save('ablation_result', result)
        stage.complete({
            'best_pipeline': result.best_pipeline.name,
            'best_score': result.best_score,
            'n_pipelines': len(result.scores),
        })

    return result