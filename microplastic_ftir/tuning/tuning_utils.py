#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tuning Utilities
=================

Shared infrastructure for Optuna-based hyperparameter optimisation:
    - ``TuningResult``:  standardised output from any tuner
    - ``create_study``:  factory for Optuna studies with sensible defaults
    - ``TuningCallback``:  rich progress reporting during tuning
    - ``get_pruner`` / ``get_sampler``:  configured Optuna components

Usage:
------
    >>> from microplastic_ftir.tuning.tuning_utils import create_study, TuningResult
    >>>
    >>> study = create_study('rf_tuning', direction='maximize')
    >>> study.optimize(objective, n_trials=100)
"""

import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from pathlib import Path

import numpy as np

from microplastic_ftir.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Optuna
try:
    import optuna
    from optuna.trial import FrozenTrial
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False
    logger.warning("Optuna not available — tuning disabled")

# Rich for progress display
try:
    from rich.console import Console
    from rich.table import Table
    HAS_RICH = True
except ImportError:
    HAS_RICH = False


# =============================================================================
# TUNING RESULT
# =============================================================================

@dataclass
class TuningResult:
    """
    Standardised output from a tuning run.

    Attributes
    ----------
    model_name : str
        Name of the tuned model.
    best_params : dict
        Best hyperparameters found.
    best_score : float
        Best validation metric value.
    best_model : Any
        Fitted model instance with best params (or None).
    study : optuna.Study or None
        Full Optuna study object.
    all_trials : list of dict
        Summary of every trial.
    total_time_s : float
        Total tuning wall-clock time in seconds.
    n_trials : int
        Number of completed trials.
    n_pruned : int
        Number of pruned trials.
    metadata : dict
        Extra information.
    """
    model_name: str
    best_params: Dict[str, Any]
    best_score: float
    best_model: Any = None
    study: Any = None  # optuna.Study
    all_trials: List[Dict[str, Any]] = field(default_factory=list)
    total_time_s: float = 0.0
    n_trials: int = 0
    n_pruned: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def print_summary(self):
        """Print a formatted summary."""
        print(f"\n{'='*70}")
        print(f"TUNING RESULT — {self.model_name}")
        print(f"{'='*70}")
        print(f"  Best score:      {self.best_score:.6f}")
        print(f"  Trials:          {self.n_trials} completed, {self.n_pruned} pruned")
        print(f"  Total time:      {self.total_time_s:.1f}s ({self.total_time_s/60:.1f}m)")
        print(f"  Best parameters:")
        for k, v in sorted(self.best_params.items()):
            print(f"    {k:30s}: {v}")
        print(f"{'='*70}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialise (excluding non-serialisable objects)."""
        return {
            'model_name': self.model_name,
            'best_params': {k: _safe_serialise(v) for k, v in self.best_params.items()},
            'best_score': float(self.best_score),
            'n_trials': self.n_trials,
            'n_pruned': self.n_pruned,
            'total_time_s': self.total_time_s,
            'metadata': self.metadata,
        }


def _safe_serialise(val: Any) -> Any:
    """Convert value to JSON-safe type."""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, (list, tuple)):
        return [_safe_serialise(v) for v in val]
    return val


# =============================================================================
# STUDY FACTORY
# =============================================================================

def create_study(
    study_name: str = "tuning",
    direction: str = "maximize",
    sampler: Optional[Any] = None,
    pruner: Optional[Any] = None,
    storage: Optional[str] = None,
    load_if_exists: bool = True,
) -> 'optuna.Study':
    """
    Create an Optuna study with sensible defaults.

    Parameters
    ----------
    study_name : str
        Study identifier.
    direction : str
        'maximize' or 'minimize'.
    sampler : optuna.samplers.BaseSampler, optional
        Defaults to TPE sampler.
    pruner : optuna.pruners.BasePruner, optional
        Defaults to MedianPruner.
    storage : str, optional
        Database URL for persistent storage.  None = in-memory.
    load_if_exists : bool
        If True and study exists in storage, resume it.

    Returns
    -------
    optuna.Study
    """
    if not HAS_OPTUNA:
        raise ImportError("Optuna is required for tuning. pip install optuna")

    if sampler is None:
        sampler = get_sampler()
    if pruner is None:
        pruner = get_pruner()

    # Suppress Optuna's verbose logging
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(
        study_name=study_name,
        direction=direction,
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        load_if_exists=load_if_exists,
    )

    logger.debug("Created Optuna study: %s (direction=%s)", study_name, direction)
    return study


def get_sampler(
    seed: int = 42,
    n_startup_trials: int = 10,
) -> 'optuna.samplers.BaseSampler':
    """
    Create the default Optuna sampler (TPE).

    Parameters
    ----------
    seed : int
        Random seed.
    n_startup_trials : int
        Number of random trials before TPE kicks in.

    Returns
    -------
    optuna.samplers.TPESampler
    """
    if not HAS_OPTUNA:
        raise ImportError("Optuna is required")

    return optuna.samplers.TPESampler(
        seed=seed,
        n_startup_trials=n_startup_trials,
        multivariate=True,
        warn_independent_sampling=False,  # Suppress warnings about independent sampling
    )


def get_pruner(
    n_startup_trials: int = 5,
    n_warmup_steps: int = 3,
    interval_steps: int = 1,
) -> 'optuna.pruners.BasePruner':
    """
    Create the default Optuna pruner (Median).

    Prunes trials whose intermediate values are worse than the
    median of previous trials at the same step.

    Parameters
    ----------
    n_startup_trials : int
        Minimum completed trials before pruning starts.
    n_warmup_steps : int
        Warmup steps per trial (no pruning during warmup).
    interval_steps : int
        Check interval.

    Returns
    -------
    optuna.pruners.MedianPruner
    """
    if not HAS_OPTUNA:
        raise ImportError("Optuna is required")

    return optuna.pruners.MedianPruner(
        n_startup_trials=n_startup_trials,
        n_warmup_steps=n_warmup_steps,
        interval_steps=interval_steps,
    )


# =============================================================================
# CALLBACK
# =============================================================================

class TuningCallback:
    """
    Optuna callback for progress logging and early termination.

    Parameters
    ----------
    n_trials : int
        Total planned trials (for progress display).
    patience : int
        Stop if best score has not improved for this many trials.
    min_delta : float
        Minimum improvement to count as "better".
    verbose : bool
        Print progress after each trial.
    """

    def __init__(
        self,
        n_trials: int = 100,
        patience: int = 30,
        min_delta: float = 1e-5,
        verbose: bool = True,
    ):
        self.n_trials = n_trials
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose

        self._best_score: float = -np.inf
        self._no_improve_count: int = 0
        self._start_time: float = time.time()
        self._trial_times: List[float] = []

    def __call__(self, study: 'optuna.Study', trial: 'FrozenTrial'):
        """Called after each trial."""
        elapsed = time.time() - self._start_time
        n_complete = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        n_pruned = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])

        # Track trial time
        if trial.duration is not None:
            self._trial_times.append(trial.duration.total_seconds())

        # Check improvement
        if trial.state == optuna.trial.TrialState.COMPLETE:
            if trial.value is not None and trial.value > self._best_score + self.min_delta:
                self._best_score = trial.value
                self._no_improve_count = 0
            else:
                self._no_improve_count += 1

        # Verbose logging
        if self.verbose and trial.state == optuna.trial.TrialState.COMPLETE:
            if n_complete % max(1, self.n_trials // 20) == 0 or n_complete <= 3:
                avg_time = np.mean(self._trial_times) if self._trial_times else 0
                eta = avg_time * max(0, self.n_trials - n_complete - n_pruned)

                logger.info(
                    "Trial %d/%d | score=%.6f | best=%.6f | "
                    "pruned=%d | elapsed=%.0fs | ETA=%.0fs | patience=%d/%d",
                    n_complete, self.n_trials,
                    trial.value if trial.value else 0,
                    self._best_score, n_pruned,
                    elapsed, eta,
                    self._no_improve_count, self.patience,
                )

        # Early termination
        if self._no_improve_count >= self.patience:
            logger.info(
                "Tuning early stop: no improvement for %d trials (best=%.6f)",
                self.patience, self._best_score,
            )
            study.stop()


# =============================================================================
# RESULT EXTRACTION HELPERS
# =============================================================================

def extract_trials_summary(study: 'optuna.Study') -> List[Dict[str, Any]]:
    """
    Extract a summary of all trials from an Optuna study.

    Parameters
    ----------
    study : optuna.Study

    Returns
    -------
    list of dict
        One dict per trial with number, value, params, state, duration.
    """
    summaries = []
    for trial in study.trials:
        duration = trial.duration.total_seconds() if trial.duration else None
        summaries.append({
            'number': trial.number,
            'value': trial.value,
            'params': trial.params,
            'state': trial.state.name,
            'duration_s': duration,
        })
    return summaries


def study_to_dataframe(study: 'optuna.Study') -> 'pd.DataFrame':
    """
    Convert Optuna study trials to a pandas DataFrame.

    Parameters
    ----------
    study : optuna.Study

    Returns
    -------
    pd.DataFrame
    """
    import pandas as pd

    records = []
    for trial in study.trials:
        row = {
            'trial': trial.number,
            'value': trial.value,
            'state': trial.state.name,
            'duration_s': trial.duration.total_seconds() if trial.duration else None,
        }
        row.update(trial.params)
        records.append(row)

    return pd.DataFrame(records)


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing tuning_utils...")
    print("=" * 60)

    if not HAS_OPTUNA:
        print("Optuna not installed — skipping")
        exit(0)

    # Test study creation
    study = create_study('test_study', direction='maximize')
    print(f"✓ Study created: {study.study_name}")

    # Test callback
    callback = TuningCallback(n_trials=10, patience=5, verbose=True)

    # Simple objective
    def objective(trial):
        x = trial.suggest_float('x', -5, 5)
        y = trial.suggest_float('y', -5, 5)
        return -(x**2 + y**2)  # maximize → optimum at (0,0)

    study.optimize(objective, n_trials=10, callbacks=[callback])

    print(f"\n✓ Optimisation complete:")
    print(f"  Best value: {study.best_value:.6f}")
    print(f"  Best params: {study.best_params}")
    print(f"  Trials: {len(study.trials)}")

    # Test summary extraction
    summaries = extract_trials_summary(study)
    assert len(summaries) == len(study.trials)
    print(f"  ✓ Extracted {len(summaries)} trial summaries")

    # Test DataFrame conversion
    df = study_to_dataframe(study)
    print(f"  ✓ DataFrame shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")

    # Test TuningResult
    result = TuningResult(
        model_name='test_model',
        best_params=study.best_params,
        best_score=study.best_value,
        study=study,
        all_trials=summaries,
        n_trials=len(study.trials),
        total_time_s=5.0,
    )
    result.print_summary()

    # Test serialisation
    d = result.to_dict()
    assert d['model_name'] == 'test_model'
    assert isinstance(d['best_score'], float)
    print(f"\n✓ TuningResult serialisation OK")

    # Test sampler / pruner
    sampler = get_sampler(seed=123)
    pruner = get_pruner(n_startup_trials=3)
    print(f"✓ Sampler: {type(sampler).__name__}")
    print(f"✓ Pruner: {type(pruner).__name__}")

    print("\n✅ All tuning_utils tests passed!")