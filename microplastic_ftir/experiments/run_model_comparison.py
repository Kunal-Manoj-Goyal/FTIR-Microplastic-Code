#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run Standard Model Comparison (stratified split)."""

from typing import Any, Dict, List, Optional
import numpy as np

from microplastic_ftir.utils.logging_utils import get_logger, log_stage_header
from microplastic_ftir.models.traditional import get_traditional_model, list_traditional_models
from microplastic_ftir.evaluation.metrics import compute_all_metrics
from microplastic_ftir.evaluation.statistical_tests import StatisticalComparator
from microplastic_ftir.evaluation.calibration import CalibrationAnalyser

logger = get_logger(__name__)


def run_model_comparison(
    config: 'Config',
    session: 'SessionManager',
    split_result: 'SplitResult',
    preprocessing_pipeline: Optional['PreprocessingPipeline'] = None,
    model_names: Optional[List[str]] = None,
    tuned_models: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluate all models on the standard stratified split.

    Parameters
    ----------
    config : Config
    session : SessionManager
    split_result : SplitResult
    preprocessing_pipeline : PreprocessingPipeline, optional
        Best pipeline from ablation study.
    model_names : list of str, optional
        Models to compare.
    tuned_models : dict, optional
        {model_name: fitted_model} from tuning.

    Returns
    -------
    dict
        {'metrics': {model: ClassificationMetrics},
         'calibration': {model: CalibrationResult},
         'comparison': ComparisonResult,
         'raw_results': {model: {'y_pred', 'y_proba'}}}
    """
    with session.stage('evaluation_standard') as stage:
        if stage.is_completed:
            logger.info("Loading cached model comparison")
            return stage.load('comparison_results')

        if model_names is None:
            model_names = list_traditional_models()

        # Preprocess
        X_train = split_result.train.X
        y_train = split_result.train.y
        X_test = split_result.test.X
        y_test = split_result.test.y

        if preprocessing_pipeline is not None:
            X_train = preprocessing_pipeline.fit_transform(X_train)
            X_test = preprocessing_pipeline.transform(X_test)

        all_metrics = {}
        all_calibration = {}
        all_raw = {}
        fold_scores = {}

        # Calibration Analyser
        cal_analyser = CalibrationAnalyser(n_bins=10)

        for model_name in model_names:
            try:
                # Use tuned model if available
                if tuned_models and model_name in tuned_models:
                    model = tuned_models[model_name]
                    if not model.is_fitted:
                        model.fit(X_train, y_train)
                else:
                    model = get_traditional_model(model_name, config=config)
                    model.fit(X_train, y_train)

                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)

                # 1. Standard Metrics
                metrics = compute_all_metrics(
                    y_test, y_pred, y_proba,
                    class_names=split_result.class_names,
                )
                all_metrics[model_name] = metrics

                # 2. Calibration Analysis
                cal_res = cal_analyser.analyse(y_test, y_proba, split_result.class_names)
                all_calibration[model_name] = cal_res

                all_raw[model_name] = {
                    'y_pred': y_pred,
                    'y_proba': y_proba,
                }
                fold_scores[model_name] = np.array([metrics.macro_f1])

                logger.info(
                    "%-20s: F1=%.4f, Acc=%.4f, ECE=%.4f",
                    model_name, metrics.macro_f1, metrics.accuracy, cal_res.ece,
                )

            except Exception as e:
                logger.error("Model %s failed: %s", model_name, e)

        # Statistical comparison
        comparison = None
        if len(fold_scores) >= 2:
            try:
                comparator = StatisticalComparator(alpha=config.experiment.alpha)
                comparison = comparator.compare_models(fold_scores)
            except Exception as e:
                logger.warning("Statistical comparison failed: %s", e)

        results = {
            'metrics': all_metrics,
            'calibration': all_calibration,
            'comparison': comparison,
            'raw_results': all_raw,
        }

        stage.save('comparison_results', results)
        stage.complete({
            'n_models': len(all_metrics),
            'best_model': max(all_metrics, key=lambda k: all_metrics[k].macro_f1) if all_metrics else None,
        })

    return results