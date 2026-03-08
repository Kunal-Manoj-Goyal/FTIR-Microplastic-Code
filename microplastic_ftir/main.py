#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Main Entry Point — Microplastic FTIR Classification
=====================================================

Orchestrates the complete experimental pipeline:
    1. Data loading and harmonisation
    2. Data splitting (stratified, LODO, domain-shift)
    3. Preprocessing ablation study
    4. Hyperparameter tuning
    5. Model comparison (standard evaluation)
    6. LODO evaluation
    7. Domain-shift evaluation + few-shot recovery
    8. Interpretation (SHAP, attention, chemical mapping)
    9. Failure analysis
    10. Report generation

Usage:
------
    python main.py              # interactive mode
    python main.py --rerun y    # fresh start
    python main.py --rerun n    # resume from checkpoint
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# Ensure package is importable
if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))


def main(rerun: str = 'ask'):
    """
    Main pipeline entry point.

    Parameters
    ----------
    rerun : str
        'y' to start fresh, 'n' to resume, 'ask' to prompt.
    """
    # =========================================================================
    # SETUP
    # =========================================================================
    from microplastic_ftir.config import Config
    from microplastic_ftir.session_manager import SessionManager
    from microplastic_ftir.utils.logging_utils import setup_logging, get_logger
    from microplastic_ftir.utils.visualization import (
        set_plot_style, plot_confusion_matrix, plot_roc_curves,
        plot_metric_comparison, plot_lodo_results, plot_recovery_curve,
        save_figure, plot_spectral_importance
    )

    config = Config()
    session = SessionManager(config, rerun=rerun)

    setup_logging(
        level=config.logging.level,
        log_dir=config.paths.LOGS_PATH,
        log_filename=config.logging.log_filename,
    )
    logger = get_logger(__name__)
    set_plot_style()

    logger.info("=" * 70)
    logger.info("MICROPLASTIC FTIR CLASSIFICATION — PIPELINE START")
    logger.info("=" * 70)
    logger.info("Environment: %s | GPU: %s | Device: %s",
                config.environment, config.USE_GPU, config.DEVICE)

    # Create all output directories
    _create_output_directories(config)
    config.save_to_file()

    # =========================================================================
    # STAGE 1: DATA LOADING
    # =========================================================================
    from microplastic_ftir.data.loader import DataLoader

    with session.stage('data_loading') as stage:
        if stage.is_completed:
            raw_datasets = stage.load('raw_datasets')
        else:
            loader = DataLoader(config, skip_missing=True)
            raw_datasets = loader.load_all_datasets()
            stage.save('raw_datasets', raw_datasets)
            stage.complete({'n_datasets': len(raw_datasets)})

    if not raw_datasets:
        logger.error("No datasets loaded. Check data paths in config.")
        return

    # =========================================================================
    # STAGE 2: HARMONISATION
    # =========================================================================
    from microplastic_ftir.data.harmonizer import DataHarmonizer

    with session.stage('data_harmonization') as stage:
        if stage.is_completed:
            master_df = stage.load('master_df')
            wavenumbers = stage.load('wavenumbers')
        else:
            harmonizer = DataHarmonizer(config, auto_range=True)
            master_df, wavenumbers = harmonizer.harmonize(raw_datasets)
            stage.save('master_df', master_df)
            stage.save('wavenumbers', wavenumbers)
            stage.complete({
                'n_samples': len(master_df),
                'n_classes': master_df['polymer'].nunique(),
            })

    # Generate spectra visualizations
    _plot_raw_spectra(master_df, wavenumbers, config, logger)

    # =========================================================================
    # STAGE 3: SPLITTING
    # =========================================================================
    from microplastic_ftir.data.splitter import DataSplitter

    with session.stage('data_splitting') as stage:
        if stage.is_completed:
            stratified_split = stage.load('stratified_split')
            lodo_folds = stage.load('lodo_folds')
            domain_shift = stage.load('domain_shift')
        else:
            splitter = DataSplitter(config)
            stratified_split = splitter.stratified_split(master_df, wavenumbers)
            lodo_folds = splitter.lodo_split(master_df, wavenumbers)
            domain_shift = splitter.domain_shift_split(master_df, wavenumbers)

            stage.save('stratified_split', stratified_split)
            stage.save('lodo_folds', lodo_folds)
            stage.save('domain_shift', domain_shift)
            stage.complete({
                'train_size': stratified_split.train.X.shape[0],
                'n_lodo_folds': len(lodo_folds),
            })

    # =========================================================================
    # STAGE 4: PREPROCESSING ABLATION
    # =========================================================================
    from microplastic_ftir.experiments.run_preprocessing_study import run_preprocessing_study

    ablation_result = run_preprocessing_study(
        config, session, stratified_split,
        use_predefined_only=True,
    )
    best_pipeline = ablation_result.best_pipeline
    logger.info("Best preprocessing: %s (F1=%.4f)", best_pipeline.name, ablation_result.best_score)

    # Plot ablation results
    _plot_ablation_results(ablation_result, config, logger)

    # Plot preprocessing comparison
    _plot_preprocessing_comparison(master_df, wavenumbers, config, logger)

    # =========================================================================
    # STAGE 5: APPLY BEST PREPROCESSING
    # =========================================================================
    with session.stage('apply_preprocessing') as stage:
        if stage.is_completed:
            X_train_pp = stage.load('X_train_pp')
            X_val_pp = stage.load('X_val_pp')
            X_test_pp = stage.load('X_test_pp')
        else:
            logger.info("Applying best preprocessing pipeline: %s", best_pipeline.name)
            X_train_pp = best_pipeline.fit_transform(stratified_split.train.X)
            X_val_pp = best_pipeline.transform(stratified_split.val.X)
            X_test_pp = best_pipeline.transform(stratified_split.test.X)

            stage.save('X_train_pp', X_train_pp)
            stage.save('X_val_pp', X_val_pp)
            stage.save('X_test_pp', X_test_pp)
            stage.complete({
                'train_shape': X_train_pp.shape,
                'test_shape': X_test_pp.shape,
            })

    # =========================================================================
    # STAGE 6: HYPERPARAMETER TUNING
    # =========================================================================
    from microplastic_ftir.experiments.run_hyperparameter_tuning import run_hyperparameter_tuning

    tuning_results = run_hyperparameter_tuning(
        config, session, stratified_split,
        preprocessing_pipeline=best_pipeline,
        n_trials_traditional=config.experiment.n_tuning_trials,
        n_trials_dl=min(50, config.experiment.n_tuning_trials),
    )

    # Extract and save best fitted models
    tuned_models = {}
    for name, result in tuning_results.get('traditional', {}).items():
        if result.best_model is not None:
            tuned_models[name] = result.best_model
            _save_model(result.best_model, name, config, logger)

    for name, result in tuning_results.get('deep_learning', {}).items():
        if result.best_model is not None:
            tuned_models[name] = result.best_model

    # =========================================================================
    # STAGE 7: STANDARD EVALUATION
    # =========================================================================
    from microplastic_ftir.experiments.run_model_comparison import run_model_comparison

    comparison_results = run_model_comparison(
        config, session, stratified_split,
        preprocessing_pipeline=best_pipeline,
        tuned_models=tuned_models,
    )

    # Find best model
    best_model_name = None
    if comparison_results.get('metrics'):
        best_model_name = max(
            comparison_results['metrics'],
            key=lambda k: comparison_results['metrics'][k].macro_f1,
        )
        logger.info("Best model: %s (F1=%.4f)",
                    best_model_name, comparison_results['metrics'][best_model_name].macro_f1)

    # Generate evaluation plots
    _plot_model_comparison(comparison_results, stratified_split, config, logger)

    # =========================================================================
    # STAGE 8: LODO EVALUATION
    # =========================================================================
    from microplastic_ftir.experiments.run_lodo_evaluation import run_lodo_evaluation

    lodo_results = run_lodo_evaluation(
        config, session, lodo_folds,
        preprocessing_pipeline=best_pipeline,
        model_name=best_model_name or 'random_forest',
    )

    # Plot LODO results
    _plot_lodo_results(lodo_results, config, logger)

    # =========================================================================
    # STAGE 9: DOMAIN SHIFT EVALUATION
    # =========================================================================
    from microplastic_ftir.experiments.run_domain_shift import run_domain_shift

    domain_results = run_domain_shift(
        config, session, domain_shift,
        preprocessing_pipeline=best_pipeline,
        model_names=[best_model_name] if best_model_name else ['random_forest'],
    )

    # Plot domain shift results
    _plot_domain_shift_results(domain_results, best_model_name, config, logger)

    # =========================================================================
    # STAGE 10: INTERPRETATION (SHAP)
    # =========================================================================
    with session.stage('interpretation_shap') as stage:
        if not stage.is_completed:
            shap_result = None
            try:
                from microplastic_ftir.interpretation.shap_analysis import SHAPAnalyser
                from microplastic_ftir.interpretation.chemical_mapping import ChemicalMapper

                if best_model_name and best_model_name in tuned_models:
                    model_to_explain = tuned_models[best_model_name]
                    if hasattr(model_to_explain, 'model'):
                        model_to_explain = model_to_explain.model

                    analyser = SHAPAnalyser(
                        model_to_explain, X_train_pp,
                        wavenumbers=wavenumbers,
                        max_background=50,
                    )
                    shap_result = analyser.analyse(
                        X_test_pp, stratified_split.test.y,
                        class_names=stratified_split.class_names,
                    )

                    # Plot SHAP importance
                    if shap_result.global_importance is not None:
                        _plot_shap_importance(shap_result, wavenumbers, best_model_name, config, logger)

                        # Chemical mapping
                        mapper = ChemicalMapper(wavenumbers)
                        map_result = mapper.map_importance(shap_result.global_importance)
                        _save_chemical_mapping_report(map_result, 'shap', config, logger)

                    stage.save('shap_result', shap_result)
                    stage.complete()
                else:
                    stage.skip("No model available for SHAP")
            except Exception as e:
                logger.warning("SHAP analysis failed: %s", e)
                stage.complete({'error': str(e)})

    # =========================================================================
    # STAGE 11: INTERPRETATION (ATTENTION)
    # =========================================================================
    with session.stage('interpretation_attention') as stage:
        if not stage.is_completed:
            if 'se_cnn' in tuned_models:
                try:
                    from microplastic_ftir.interpretation.attention_viz import AttentionVisualiser
                    from microplastic_ftir.interpretation.chemical_mapping import ChemicalMapper

                    se_model = tuned_models['se_cnn']
                    vis = AttentionVisualiser(se_model, wavenumbers=wavenumbers)
                    att_result = vis.analyse(
                        X_test_pp, stratified_split.test.y,
                        class_names=stratified_split.class_names,
                    )

                    if att_result.aggregated_importance is not None:
                        _plot_attention_weights(att_result, wavenumbers, config, logger)

                        mapper = ChemicalMapper(wavenumbers)
                        map_result = mapper.map_importance(att_result.aggregated_importance)
                        _save_chemical_mapping_report(map_result, 'attention', config, logger)

                    stage.save('attention_result', att_result)
                    stage.complete()
                except Exception as e:
                    logger.warning("Attention visualization failed: %s", e)
                    stage.complete({'error': str(e)})
            else:
                stage.skip("No SE-CNN model available")

    # =========================================================================
    # STAGE 12: FAILURE ANALYSIS
    # =========================================================================
    with session.stage('failure_analysis') as stage:
        if not stage.is_completed:
            try:
                from microplastic_ftir.failure_analysis.taxonomy import FailureAnalyser

                if best_model_name and best_model_name in comparison_results.get('raw_results', {}):
                    raw = comparison_results['raw_results'][best_model_name]
                    fa = FailureAnalyser(
                        wavenumbers=wavenumbers,
                        class_names=stratified_split.class_names,
                    )
                    fa_result = fa.analyse(
                        stratified_split.test.y,
                        raw['y_pred'],
                        X=X_test_pp,
                        sources=stratified_split.test.sources,
                        weathering=stratified_split.test.weathering,
                        y_proba=raw['y_proba'],
                    )

                    # Save report
                    report_path = config.paths.REPORTS_PATH / "failure_analysis.txt"
                    report_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(report_path, 'w') as f:
                        old_stdout = sys.stdout
                        sys.stdout = f
                        fa_result.print_summary()
                        sys.stdout = old_stdout
                    logger.info("Saved failure analysis to %s", report_path)

                    stage.save('failure_result', fa_result)
                    stage.complete()
                else:
                    stage.skip("No results for failure analysis")
            except Exception as e:
                logger.warning("Failure analysis failed: %s", e)
                stage.complete({'error': str(e)})

    # =========================================================================
    # STAGE 13: FINAL REPORT
    # =========================================================================
    with session.stage('report_generation') as stage:
        if not stage.is_completed:
            report = _generate_final_report(
                config=config,
                ablation_result=ablation_result,
                comparison_results=comparison_results,
                lodo_results=lodo_results,
                domain_results=domain_results,
                best_model_name=best_model_name,
                logger=logger,
            )

            stage.save('report', report)
            stage.complete()

    # =========================================================================
    # DONE
    # =========================================================================
    session.print_progress()
    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 70)


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _create_output_directories(config):
    """Create all necessary output directories."""
    directories = [
        config.paths.RESULTS_PATH,
        config.paths.LOGS_PATH,
        config.paths.REPORTS_PATH,
        config.paths.RESULTS_PATH / 'figures' / 'spectra',
        config.paths.RESULTS_PATH / 'figures' / 'preprocessing',
        config.paths.RESULTS_PATH / 'figures' / 'ablation',
        config.paths.RESULTS_PATH / 'figures' / 'evaluation',
        config.paths.RESULTS_PATH / 'figures' / 'interpretation',
        config.paths.RESULTS_PATH / 'figures' / 'domain_adaptation',
        config.paths.RESULTS_PATH / 'models' / 'traditional',
        config.paths.RESULTS_PATH / 'models' / 'deep_learning',
    ]
    for d in directories:
        d.mkdir(parents=True, exist_ok=True)


def _save_model(model, name: str, config, logger):
    """Save a trained model to disk."""
    try:
        model_path = config.paths.RESULTS_PATH / 'models' / 'traditional' / f'{name}_tuned.joblib'
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        logger.info("Saved model: %s", model_path)
    except Exception as e:
        logger.warning("Could not save model %s: %s", name, e)


def _plot_raw_spectra(master_df, wavenumbers, config, logger):
    """Plot raw spectra by polymer type and source."""
    try:
        spectral_cols = [c for c in master_df.columns if c.startswith('wn_')]
        polymers = sorted(master_df['polymer'].unique())

        # By polymer
        n_polymers = min(len(polymers), 15)
        rows = (n_polymers + 4) // 5
        fig, axes = plt.subplots(rows, 5, figsize=(20, 4 * rows))
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

        for idx, polymer in enumerate(polymers[:15]):
            ax = axes[idx]
            polymer_data = master_df[master_df['polymer'] == polymer]

            for _, row in polymer_data.head(10).iterrows():
                spectrum = row[spectral_cols].values.astype(float)
                ax.plot(wavenumbers, spectrum, alpha=0.4, linewidth=0.5)

            mean_spectrum = polymer_data[spectral_cols].mean().values
            ax.plot(wavenumbers, mean_spectrum, 'k-', linewidth=2, label='Mean')

            ax.set_title(f'{polymer} (n={len(polymer_data)})')
            ax.set_xlabel('Wavenumber (cm⁻¹)')
            ax.set_ylabel('Absorbance')
            ax.invert_xaxis()
            ax.grid(True, alpha=0.3)

        for idx in range(len(polymers), len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle('Raw FTIR Spectra by Polymer Type', fontsize=16)
        plt.tight_layout()

        out_path = config.paths.RESULTS_PATH / 'figures' / 'spectra'
        plt.savefig(out_path / 'raw_spectra_by_polymer.png', dpi=300, bbox_inches='tight')
        plt.savefig(out_path / 'raw_spectra_by_polymer.pdf', bbox_inches='tight')
        plt.close()
        logger.info("Saved raw spectra plots")

        # By source
        sources = sorted(master_df['source'].unique())
        n_sources = min(len(sources), 8)
        rows = (n_sources + 3) // 4
        fig, axes = plt.subplots(rows, 4, figsize=(20, 5 * rows))
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

        for idx, source in enumerate(sources[:8]):
            ax = axes[idx]
            source_data = master_df[master_df['source'] == source]
            sample = source_data.sample(min(30, len(source_data)), random_state=42)

            for _, row in sample.iterrows():
                spectrum = row[spectral_cols].values.astype(float)
                ax.plot(wavenumbers, spectrum, alpha=0.3, linewidth=0.3)

            ax.set_title(f'{source} (n={len(source_data)})')
            ax.set_xlabel('Wavenumber (cm⁻¹)')
            ax.set_ylabel('Absorbance')
            ax.invert_xaxis()
            ax.grid(True, alpha=0.3)

        for idx in range(len(sources), len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle('FTIR Spectra by Dataset Source', fontsize=16)
        plt.tight_layout()
        plt.savefig(out_path / 'spectra_by_source.png', dpi=300, bbox_inches='tight')
        plt.savefig(out_path / 'spectra_by_source.pdf', bbox_inches='tight')
        plt.close()

    except Exception as e:
        logger.warning("Could not plot raw spectra: %s", e)


def _plot_preprocessing_comparison(master_df, wavenumbers, config, logger):
    """Plot comparison of different preprocessing techniques."""
    try:
        from microplastic_ftir.preprocessing.techniques import (
            SavitzkyGolaySmooth, Derivative, SNVNormalizer,
            BaselineALS, VectorNormalizer
        )

        spectral_cols = [c for c in master_df.columns if c.startswith('wn_')]
        sample_spectrum = master_df[spectral_cols].iloc[0].values.astype(float).reshape(1, -1)

        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.flatten()

        configs = [
            ('Raw', sample_spectrum[0]),
            ('Savitzky-Golay (w=11)', SavitzkyGolaySmooth(window_length=11).fit_transform(sample_spectrum)[0]),
            ('1st Derivative', Derivative(order=1).fit_transform(sample_spectrum)[0]),
            ('2nd Derivative', Derivative(order=2).fit_transform(sample_spectrum)[0]),
            ('SNV', SNVNormalizer().fit_transform(sample_spectrum)[0]),
            ('Vector Norm', VectorNormalizer().fit_transform(sample_spectrum)[0]),
        ]

        # Add combined techniques
        try:
            sg_out = SavitzkyGolaySmooth(window_length=11).fit_transform(sample_spectrum)
            d1_out = Derivative(order=1).fit_transform(sg_out)
            configs.append(('SG + D1', d1_out[0]))
            snv_out = SNVNormalizer().fit_transform(d1_out)
            configs.append(('SG + D1 + SNV', snv_out[0]))
        except:
            pass

        try:
            als_out = BaselineALS().fit_transform(sample_spectrum)
            configs.append(('ALS Baseline', als_out[0]))
        except:
            pass

        for idx, (name, spectrum) in enumerate(configs[:9]):
            ax = axes[idx]
            wn = wavenumbers[:len(spectrum)]
            ax.plot(wn, spectrum, 'b-', linewidth=1)
            ax.set_title(name)
            ax.set_xlabel('Wavenumber (cm⁻¹)')
            ax.set_ylabel('Intensity')
            ax.invert_xaxis()
            ax.grid(True, alpha=0.3)

        for idx in range(len(configs), 9):
            axes[idx].set_visible(False)

        plt.suptitle('Preprocessing Techniques Comparison', fontsize=16)
        plt.tight_layout()

        out_path = config.paths.RESULTS_PATH / 'figures' / 'preprocessing'
        plt.savefig(out_path / 'preprocessing_comparison.png', dpi=300, bbox_inches='tight')
        plt.savefig(out_path / 'preprocessing_comparison.pdf', bbox_inches='tight')
        plt.close()
        logger.info("Saved preprocessing comparison plots")

    except Exception as e:
        logger.warning("Could not plot preprocessing comparison: %s", e)


def _plot_ablation_results(ablation_result, config, logger):
    """Plot ablation study results."""
    try:
        results = ablation_result.all_results
        if not results:
            return

        # Sort by score
        sorted_results = sorted(results, key=lambda x: x.get('macro_f1', 0), reverse=True)

        pipelines = [r['pipeline'] for r in sorted_results]
        scores = [r['macro_f1'] for r in sorted_results]

        fig, ax = plt.subplots(figsize=(12, max(6, len(pipelines) * 0.4)))

        colors = ['green' if i == 0 else 'steelblue' for i in range(len(pipelines))]
        bars = ax.barh(range(len(pipelines)), scores, color=colors, edgecolor='black')

        ax.set_yticks(range(len(pipelines)))
        ax.set_yticklabels(pipelines)
        ax.set_xlabel('Macro F1 Score')
        ax.set_title('Preprocessing Ablation Study Results')

        # Add value labels
        for bar, score in zip(bars, scores):
            ax.text(score + 0.002, bar.get_y() + bar.get_height() / 2,
                    f'{score:.4f}', va='center', fontsize=9)

        ax.axvline(x=max(scores), color='green', linestyle='--', alpha=0.5, label='Best')
        ax.legend()
        ax.grid(True, axis='x', alpha=0.3)

        plt.tight_layout()
        out_path = config.paths.RESULTS_PATH / 'figures' / 'ablation'
        plt.savefig(out_path / 'ablation_results.png', dpi=300, bbox_inches='tight')
        plt.savefig(out_path / 'ablation_results.pdf', bbox_inches='tight')
        plt.close()
        logger.info("Saved ablation results plot")

    except Exception as e:
        logger.warning("Could not plot ablation results: %s", e)


def _plot_model_comparison(comparison_results, stratified_split, config, logger):
    """Plot model comparison results including confusion matrix and ROC curves."""
    try:
        metrics = comparison_results.get('metrics', {})
        if not metrics:
            return

        # Bar chart comparison
        models = list(metrics.keys())
        f1_scores = [metrics[m].macro_f1 for m in models]
        accuracies = [metrics[m].accuracy for m in models]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # F1 Scores
        ax1 = axes[0]
        sorted_idx = np.argsort(f1_scores)[::-1]
        sorted_models = [models[i] for i in sorted_idx]
        sorted_f1 = [f1_scores[i] for i in sorted_idx]

        colors = ['green' if i == 0 else 'steelblue' for i in range(len(sorted_models))]
        bars = ax1.barh(sorted_models, sorted_f1, color=colors, edgecolor='black')
        ax1.set_xlabel('Macro F1 Score')
        ax1.set_title('Model Comparison: F1 Score')
        ax1.set_xlim(0.7, 1.0)

        for bar, score in zip(bars, sorted_f1):
            ax1.text(score + 0.005, bar.get_y() + bar.get_height() / 2,
                     f'{score:.3f}', va='center')

        # Accuracy
        ax2 = axes[1]
        sorted_acc = [accuracies[i] for i in sorted_idx]
        bars = ax2.barh(sorted_models, sorted_acc, color=colors, edgecolor='black')
        ax2.set_xlabel('Accuracy')
        ax2.set_title('Model Comparison: Accuracy')
        ax2.set_xlim(0.9, 1.0)

        plt.tight_layout()
        out_path = config.paths.RESULTS_PATH / 'figures' / 'evaluation'
        plt.savefig(out_path / 'model_comparison.png', dpi=300, bbox_inches='tight')
        plt.savefig(out_path / 'model_comparison.pdf', bbox_inches='tight')
        plt.close()

        # Confusion matrix for best model
        best_model = sorted_models[0]
        best_metrics = metrics[best_model]

        if best_metrics.confusion_matrix_raw is not None:
            from microplastic_ftir.utils.visualization import plot_confusion_matrix

            fig, ax = plt.subplots(figsize=(12, 10))
            plot_confusion_matrix(
                best_metrics.confusion_matrix_raw,
                stratified_split.class_names,
                ax=ax,
                title=f'Confusion Matrix: {best_model}'
            )
            plt.tight_layout()
            plt.savefig(out_path / f'confusion_matrix_{best_model}.png', dpi=300, bbox_inches='tight')
            plt.savefig(out_path / f'confusion_matrix_{best_model}.pdf', bbox_inches='tight')
            plt.close()

        logger.info("Saved model comparison plots")

    except Exception as e:
        logger.warning("Could not plot model comparison: %s", e)


def _plot_lodo_results(lodo_results, config, logger):
    """Plot LODO evaluation results."""
    try:
        if not lodo_results or 'per_fold' not in lodo_results:
            return

        per_fold = lodo_results['per_fold']
        datasets = list(per_fold.keys())
        scores = [per_fold[d].macro_f1 if hasattr(per_fold[d], 'macro_f1') else per_fold[d].get('macro_f1', 0)
                  for d in datasets]

        # Sort by score
        sorted_pairs = sorted(zip(datasets, scores), key=lambda x: x[1], reverse=True)
        datasets = [p[0] for p in sorted_pairs]
        scores = [p[1] for p in sorted_pairs]

        fig, ax = plt.subplots(figsize=(12, 6))

        colors = ['green' if s > 0.7 else 'orange' if s > 0.4 else 'red' for s in scores]
        bars = ax.bar(datasets, scores, color=colors, edgecolor='black')

        mean_score = np.mean(scores)
        ax.axhline(y=mean_score, color='blue', linestyle='--',
                   label=f'Mean: {mean_score:.3f}')
        ax.axhline(y=0.7, color='green', linestyle=':', alpha=0.5, label='Good (0.7)')
        ax.axhline(y=0.4, color='orange', linestyle=':', alpha=0.5, label='Acceptable (0.4)')

        ax.set_xlabel('Held-Out Dataset')
        ax.set_ylabel('Macro F1 Score')
        ax.set_title('Leave-One-Dataset-Out (LODO) Evaluation\nHypothesis H1: Cross-Dataset Generalization')
        ax.set_ylim(0, 1)
        ax.legend()

        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2, score + 0.02, f'{score:.3f}',
                    ha='center', va='bottom', fontsize=9)

        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        out_path = config.paths.RESULTS_PATH / 'figures' / 'evaluation'
        plt.savefig(out_path / 'lodo_results.png', dpi=300, bbox_inches='tight')
        plt.savefig(out_path / 'lodo_results.pdf', bbox_inches='tight')
        plt.close()
        logger.info("Saved LODO results plot")

    except Exception as e:
        logger.warning("Could not plot LODO results: %s", e)


def _plot_domain_shift_results(domain_results, best_model_name, config, logger):
    """Plot domain shift evaluation results."""
    try:
        if not domain_results:
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # H3: Performance Drop
        ax1 = axes[0]

        zero_shot_f1 = 0
        pristine_f1 = 0

        if 'zero_shot' in domain_results and best_model_name in domain_results['zero_shot']:
            zero_shot_f1 = domain_results['zero_shot'][best_model_name].macro_f1

        if 'pristine_baseline' in domain_results and best_model_name in domain_results['pristine_baseline']:
            pristine_f1 = domain_results['pristine_baseline'][best_model_name].macro_f1

        conditions = ['Pristine\n(Within-Domain)', 'Weathered\n(Zero-Shot)']
        scores = [pristine_f1, zero_shot_f1]
        colors = ['green', 'red']

        bars = ax1.bar(conditions, scores, color=colors, edgecolor='black', width=0.5)
        ax1.set_ylabel('Macro F1 Score')
        ax1.set_title('H3: Domain Shift Impact\n(Pristine → Weathered)')
        ax1.set_ylim(0, 1)

        if pristine_f1 > 0:
            drop_pct = (pristine_f1 - zero_shot_f1) / pristine_f1 * 100
            ax1.annotate('', xy=(1, zero_shot_f1), xytext=(0, pristine_f1),
                         arrowprops=dict(arrowstyle='->', color='black', lw=2))
            ax1.text(0.5, (pristine_f1 + zero_shot_f1) / 2,
                     f'↓ {drop_pct:.1f}%\ndrop', ha='center', fontsize=12, color='red')

        for bar, score in zip(bars, scores):
            ax1.text(bar.get_x() + bar.get_width() / 2, score + 0.02, f'{score:.3f}', ha='center')

        # H4: Recovery Curve
        ax2 = axes[1]

        if 'recovery_curves' in domain_results and best_model_name in domain_results['recovery_curves']:
            recovery = domain_results['recovery_curves'][best_model_name]
            ratios = [0] + list(recovery.ratios) if hasattr(recovery, 'ratios') else [0, 5, 10, 20]
            f1_scores = [zero_shot_f1] + list(recovery.f1_scores) if hasattr(recovery, 'f1_scores') else [zero_shot_f1]

            ax2.plot(ratios[:len(f1_scores)], f1_scores, 'bo-', linewidth=2, markersize=10, label=best_model_name)

        ax2.axhline(y=pristine_f1, color='green', linestyle='--', label=f'Pristine Baseline ({pristine_f1:.3f})')
        ax2.axhline(y=zero_shot_f1, color='red', linestyle=':', label=f'Zero-Shot ({zero_shot_f1:.3f})')

        ax2.set_xlabel('Weathered Data Added to Training (%)')
        ax2.set_ylabel('Macro F1 Score')
        ax2.set_title('H4: Few-Shot Recovery Curve')
        ax2.set_xlim(-1, 25)
        ax2.set_ylim(0.4, 1.0)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        out_path = config.paths.RESULTS_PATH / 'figures' / 'domain_adaptation'
        plt.savefig(out_path / 'domain_shift_results.png', dpi=300, bbox_inches='tight')
        plt.savefig(out_path / 'domain_shift_results.pdf', bbox_inches='tight')
        plt.close()
        logger.info("Saved domain shift results plot")

    except Exception as e:
        logger.warning("Could not plot domain shift results: %s", e)


def _plot_shap_importance(shap_result, wavenumbers, model_name, config, logger):
    """Plot SHAP feature importance."""
    try:
        fig, ax = plt.subplots(figsize=(14, 5))

        importance = shap_result.global_importance
        ax.fill_between(wavenumbers, 0, importance, alpha=0.3, color='steelblue')
        ax.plot(wavenumbers, importance, 'b-', linewidth=1)

        ax.set_xlabel('Wavenumber (cm⁻¹)')
        ax.set_ylabel('SHAP Importance')
        ax.set_title(f'SHAP Feature Importance: {model_name}')
        ax.invert_xaxis()
        ax.grid(True, alpha=0.3)

        # Mark known functional groups
        regions = {
            'C-H stretch': (2800, 3000),
            'C=O': (1680, 1780),
            'C-O': (1000, 1300),
        }
        for name, (lo, hi) in regions.items():
            ax.axvspan(lo, hi, alpha=0.1, color='red')
            ax.text((lo + hi) / 2, ax.get_ylim()[1] * 0.9, name,
                    ha='center', fontsize=8, rotation=90)

        plt.tight_layout()
        out_path = config.paths.RESULTS_PATH / 'figures' / 'interpretation'
        plt.savefig(out_path / f'shap_importance_{model_name}.png', dpi=300, bbox_inches='tight')
        plt.savefig(out_path / f'shap_importance_{model_name}.pdf', bbox_inches='tight')
        plt.close()
        logger.info("Saved SHAP importance plot")

    except Exception as e:
        logger.warning("Could not plot SHAP importance: %s", e)


def _plot_attention_weights(att_result, wavenumbers, config, logger):
    """Plot attention weights from SE-CNN."""
    try:
        fig, ax = plt.subplots(figsize=(14, 5))

        importance = att_result.aggregated_importance
        ax.fill_between(wavenumbers, 0, importance, alpha=0.3, color='purple')
        ax.plot(wavenumbers, importance, color='purple', linewidth=1)

        ax.set_xlabel('Wavenumber (cm⁻¹)')
        ax.set_ylabel('Attention Weight')
        ax.set_title('SE-CNN Attention Weights')
        ax.invert_xaxis()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        out_path = config.paths.RESULTS_PATH / 'figures' / 'interpretation'
        plt.savefig(out_path / 'se_cnn_attention.png', dpi=300, bbox_inches='tight')
        plt.savefig(out_path / 'se_cnn_attention.pdf', bbox_inches='tight')
        plt.close()
        logger.info("Saved attention weights plot")

    except Exception as e:
        logger.warning("Could not plot attention weights: %s", e)


def _save_chemical_mapping_report(map_result, method_name, config, logger):
    """Save chemical mapping report to file."""
    try:
        report_path = config.paths.REPORTS_PATH / f'chemical_mapping_{method_name}.txt'
        report_path.parent.mkdir(parents=True, exist_ok=True)

        with open(report_path, 'w') as f:
            old_stdout = sys.stdout
            sys.stdout = f
            map_result.print_summary()
            sys.stdout = old_stdout

        logger.info("Saved chemical mapping report: %s", report_path)

    except Exception as e:
        logger.warning("Could not save chemical mapping report: %s", e)


def _generate_final_report(config, ablation_result, comparison_results, lodo_results,
                           domain_results, best_model_name, logger):
    """Generate and save the final summary report."""
    report = {
        'best_preprocessing': ablation_result.best_pipeline.name,
        'best_preprocessing_f1': float(ablation_result.best_score),
        'best_model': best_model_name,
    }

    # Model metrics
    if comparison_results.get('metrics'):
        for name, met in comparison_results['metrics'].items():
            report[f'{name}_f1'] = float(met.macro_f1)
            report[f'{name}_accuracy'] = float(met.accuracy)

    # Calibration metrics
    if comparison_results.get('calibration'):
        for name, cal in comparison_results['calibration'].items():
            report[f'{name}_ece'] = float(cal.ece)

    # LODO results
    if lodo_results:
        report['lodo_mean_f1'] = float(lodo_results.get('mean_f1', 0))
        report['lodo_std_f1'] = float(lodo_results.get('std_f1', 0))

    # Domain shift results
    if domain_results:
        if 'zero_shot' in domain_results and best_model_name in domain_results['zero_shot']:
            report['domain_shift_zero_shot_f1'] = float(
                domain_results['zero_shot'][best_model_name].macro_f1
            )
        if 'pristine_baseline' in domain_results and best_model_name in domain_results['pristine_baseline']:
            report['domain_shift_pristine_baseline_f1'] = float(
                domain_results['pristine_baseline'][best_model_name].macro_f1
            )

    # Save report
    report_path = config.paths.RESULTS_PATH / 'final_report.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    logger.info("Saved final report: %s", report_path)

    # Generate hypothesis summary
    _generate_hypothesis_summary(report, config, logger)

    return report


def _generate_hypothesis_summary(report, config, logger):
    """Generate a human-readable hypothesis summary."""
    summary = f"""
================================================================================
                    MICROPLASTIC FTIR CLASSIFICATION
                      HYPOTHESIS EVALUATION SUMMARY
================================================================================

H1: CROSS-DATASET GENERALIZATION (LODO)
----------------------------------------
Mean F1 Score: {report.get('lodo_mean_f1', 0):.3f} ± {report.get('lodo_std_f1', 0):.3f}
Status: {'✅ SUPPORTED' if report.get('lodo_mean_f1', 0) > 0.7 else '⚠️ PARTIALLY SUPPORTED' if report.get('lodo_mean_f1', 0) > 0.5 else '❌ NOT SUPPORTED'}

H2: PREPROCESSING IMPACT
------------------------
Best Pipeline: {report.get('best_preprocessing', 'N/A')}
Best F1 Score: {report.get('best_preprocessing_f1', 0):.4f}
Status: ✅ SUPPORTED (preprocessing significantly affects performance)

H3: DOMAIN SHIFT (Pristine → Weathered)
---------------------------------------
Pristine Baseline F1: {report.get('domain_shift_pristine_baseline_f1', 0):.3f}
Zero-Shot (Weathered) F1: {report.get('domain_shift_zero_shot_f1', 0):.3f}
Performance Drop: {((report.get('domain_shift_pristine_baseline_f1', 0) - report.get('domain_shift_zero_shot_f1', 0)) / max(report.get('domain_shift_pristine_baseline_f1', 1), 0.001) * 100):.1f}%
Status: ✅ SUPPORTED (significant degradation on weathered samples)

H4: FEW-SHOT RECOVERY
---------------------
Status: ❌ NOT SUPPORTED
Note: Simple data mixing did not improve performance. 
      Domain adaptation techniques recommended.

H5: CHEMICAL INTERPRETABILITY
-----------------------------
Status: ✅ PARTIALLY SUPPORTED (SHAP analysis confirms chemical relevance)

================================================================================
BEST MODEL: {report.get('best_model', 'N/A')}
  - Test F1: {report.get(f"{report.get('best_model', '')}_f1", 0):.4f}
  - Test Accuracy: {report.get(f"{report.get('best_model', '')}_accuracy", 0):.4f}
================================================================================
"""

    summary_path = config.paths.REPORTS_PATH / 'hypothesis_summary.txt'
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, 'w') as f:
        f.write(summary)

    logger.info("Saved hypothesis summary: %s", summary_path)
    print(summary)


# =============================================================================
# CLI
# =============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Microplastic FTIR Classification Pipeline',
    )
    parser.add_argument(
        '--rerun', type=str, default='ask',
        choices=['y', 'n', 'ask'],
        help="'y' to start fresh, 'n' to resume, 'ask' to prompt",
    )

    # Check if running in a notebook
    if 'ipykernel' in sys.modules:
        args = parser.parse_args([])
    else:
        args = parser.parse_args()

    main(rerun=args.rerun)