#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run Domain Shift Evaluation (Hypotheses H3, H4)."""

from typing import Any, Dict, List, Optional

import pandas as pd

from microplastic_ftir.utils.logging_utils import get_logger, log_stage_header, log_metric
from microplastic_ftir.models.traditional import get_traditional_model
from microplastic_ftir.evaluation.metrics import compute_all_metrics
from microplastic_ftir.domain_adaptation.few_shot import FewShotAdapter

logger = get_logger(__name__)


def run_domain_shift(
    config: 'Config',
    session: 'SessionManager',
    domain_shift_result: 'DomainShiftResult',
    preprocessing_pipeline: Optional['PreprocessingPipeline'] = None,
    model_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Run domain shift evaluation and few-shot recovery.

    Parameters
    ----------
    config : Config
    session : SessionManager
    domain_shift_result : DomainShiftResult
        From DataSplitter.domain_shift_split().
    preprocessing_pipeline : PreprocessingPipeline, optional
    model_names : list of str, optional
        Models to evaluate.

    Returns
    -------
    dict
        {'zero_shot': {model: metrics},
         'recovery_curves': {model: RecoveryCurveResult},
         'pristine_baseline': {model: metrics}}
    """
    with session.stage('evaluation_domain_shift') as stage:
        if stage.is_completed:
            logger.info("Loading cached domain shift results")
            return stage.load('domain_shift_results')

        log_stage_header(logger, 'domain_shift', 'Pristine → Weathered evaluation')

        if model_names is None:
            model_names = ['random_forest']

        base_split = domain_shift_result.base_split
        if base_split is None:
            logger.warning("No domain shift split available")
            stage.skip("No weathered data")
            return {}

        zero_shot_metrics = {}
        recovery_curves = {}
        pristine_metrics = {}

        for model_name in model_names:
            try:
                # --- Zero-shot: train pristine, test weathered ---
                X_train = base_split.train.X
                y_train = base_split.train.y
                X_test = base_split.test.X
                y_test = base_split.test.y

                if preprocessing_pipeline is not None:
                    X_train = preprocessing_pipeline.fit_transform(X_train)
                    X_test = preprocessing_pipeline.transform(X_test)

                model = get_traditional_model(model_name)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)

                metrics = compute_all_metrics(
                    y_test, y_pred, y_proba,
                    class_names=base_split.class_names,
                )
                zero_shot_metrics[model_name] = metrics

                log_metric(
                    logger, 'zero_shot_f1', metrics.macro_f1,
                    context=model_name,
                )

                # --- Recovery curve ---
                adapter = FewShotAdapter(
                    config=config,
                    ratios=list(config.experiment.few_shot_ratios),
                    n_repeats=3,
                )

                recovery = adapter.run_recovery_experiment(
                    model_name=model_name,
                    X_pristine_train=base_split.train.X,
                    y_pristine_train=base_split.train.y,
                    X_weathered=base_split.test.X,
                    y_weathered=base_split.test.y,
                    X_pristine_val=base_split.val.X if base_split.val else None,
                    y_pristine_val=base_split.val.y if base_split.val else None,
                    class_names=base_split.class_names,
                )
                recovery_curves[model_name] = recovery

                # Save curve data for plotting later
                curve_df = pd.DataFrame([
                    {'ratio': p.ratio, 'f1': p.macro_f1, 'acc': p.accuracy}
                    for p in recovery.points
                ])

                out_path = config.paths.RESULTS_PATH / "domain_adaptation" / f"recovery_{model_name}.csv"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                curve_df.to_csv(out_path, index=False)
                
                logger.info(
                    "Saved recovery curve for %s to %s",
                    model_name, out_path
                )

            except Exception as e:
                logger.error("Domain shift for %s failed: %s", model_name, e)

        # --- Pristine-only baseline ---
        pristine_split = domain_shift_result.pristine_only_split
        if pristine_split is not None:
            for model_name in model_names:
                try:
                    X_tr = pristine_split.train.X
                    y_tr = pristine_split.train.y
                    X_te = pristine_split.test.X
                    y_te = pristine_split.test.y

                    if preprocessing_pipeline is not None:
                        X_tr = preprocessing_pipeline.fit_transform(X_tr)
                        X_te = preprocessing_pipeline.transform(X_te)

                    m = get_traditional_model(model_name)
                    m.fit(X_tr, y_tr)
                    p = m.predict(X_te)
                    pr = m.predict_proba(X_te)

                    met = compute_all_metrics(
                        y_te, p, pr,
                        class_names=pristine_split.class_names,
                    )
                    pristine_metrics[model_name] = met

                    log_metric(
                        logger, 'pristine_baseline_f1', met.macro_f1,
                        context=model_name,
                    )
                except Exception as e:
                    logger.error("Pristine baseline %s failed: %s", model_name, e)

        results = {
            'zero_shot': zero_shot_metrics,
            'recovery_curves': recovery_curves,
            'pristine_baseline': pristine_metrics,
        }

        stage.save('domain_shift_results', results)
        stage.complete({
            'n_models': len(zero_shot_metrics),
        })

    return results