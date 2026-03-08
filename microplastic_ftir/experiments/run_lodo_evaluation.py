#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run Leave-One-Dataset-Out Evaluation (Hypothesis H1)."""

from typing import Any, Dict, List, Optional
import numpy as np

from microplastic_ftir.utils.logging_utils import get_logger, log_stage_header, log_metric
from microplastic_ftir.models.traditional import get_traditional_model
from microplastic_ftir.evaluation.metrics import compute_all_metrics

logger = get_logger(__name__)


def run_lodo_evaluation(
    config: 'Config',
    session: 'SessionManager',
    lodo_result: 'LODOResult',
    preprocessing_pipeline: Optional['PreprocessingPipeline'] = None,
    model_name: str = 'random_forest',
    model_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run LODO evaluation across all folds.

    Parameters
    ----------
    config : Config
    session : SessionManager
    lodo_result : LODOResult
        LODO folds from DataSplitter.
    preprocessing_pipeline : PreprocessingPipeline, optional
    model_name : str
        Model to evaluate.
    model_params : dict, optional

    Returns
    -------
    dict
        {'per_fold': {held_out: ClassificationMetrics},
         'mean_f1': float, 'std_f1': float,
         'stratified_f1': float (for H1 comparison)}
    """
    with session.stage('evaluation_lodo') as stage:
        if stage.is_completed:
            logger.info("Loading cached LODO results")
            return stage.load('lodo_results')

        log_stage_header(logger, 'lodo_evaluation', f'LODO with {model_name}')

        per_fold_metrics = {}
        fold_f1s = []

        for held_out_name, fold in lodo_result:
            try:
                X_train = fold.train.X
                y_train = fold.train.y
                X_test = fold.test.X
                y_test = fold.test.y

                if preprocessing_pipeline is not None:
                    X_train = preprocessing_pipeline.fit_transform(X_train)
                    X_test = preprocessing_pipeline.transform(X_test)

                model = get_traditional_model(
                    model_name, **(model_params or {}),
                )
                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)

                metrics = compute_all_metrics(
                    y_test, y_pred, y_proba,
                    class_names=fold.class_names,
                )

                per_fold_metrics[held_out_name] = metrics
                fold_f1s.append(metrics.macro_f1)

                log_metric(
                    logger, 'macro_f1', metrics.macro_f1,
                    context=f'LODO hold-out={held_out_name}',
                )

            except Exception as e:
                logger.error("LODO fold %s failed: %s", held_out_name, e)

        mean_f1 = float(np.mean(fold_f1s)) if fold_f1s else 0.0
        std_f1 = float(np.std(fold_f1s)) if fold_f1s else 0.0

        logger.info(
            "LODO complete: mean_F1=%.4f ± %.4f across %d folds",
            mean_f1, std_f1, len(fold_f1s),
        )

        results = {
            'per_fold': per_fold_metrics,
            'fold_f1s': fold_f1s,
            'mean_f1': mean_f1,
            'std_f1': std_f1,
            'model_name': model_name,
        }

        stage.save('lodo_results', results)
        stage.complete({
            'mean_f1': mean_f1,
            'std_f1': std_f1,
            'n_folds': len(fold_f1s),
        })

    return results