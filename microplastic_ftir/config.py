#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Configuration Module for Microplastic FTIR Classification
==========================================================

This module provides centralized configuration management for the entire project.
It handles:
    - Automatic environment detection (Kaggle, Colab, Local)
    - Path configuration for each environment
    - Experiment parameters
    - Model hyperparameters
    - Preprocessing settings
    - Dataset configurations
    - Logging settings

The configuration is designed to be:
    - Platform-agnostic (works on Kaggle, Colab, and local machines)
    - Fail-safe (sensible defaults for all parameters)
    - Extensible (easy to add new parameters)
    - Serializable (can be saved/loaded for reproducibility)

Usage:
------
    >>> from microplastic_ftir.config import Config, get_config
    >>> 
    >>> # Auto-detect environment
    >>> config = Config()
    >>> 
    >>> # Or specify environment explicitly
    >>> config = Config(environment='kaggle')
    >>> 
    >>> # Access paths
    >>> print(config.DATA_DIR)
    >>> print(config.OUTPUT_DIR)
    >>> 
    >>> # Access parameters
    >>> print(config.RANDOM_STATE)
    >>> print(config.N_SPLITS)

Author: Your Name
Date: 2024
"""

import os
import json
import platform
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Tuple, Union
from datetime import datetime
import warnings


# =============================================================================
# ENVIRONMENT DETECTION
# =============================================================================

class EnvironmentDetector:
    """
    Automatically detect the runtime environment.
    
    Supported environments:
        - 'kaggle': Kaggle Notebooks
        - 'colab': Google Colab
        - 'local': Local machine (Windows, Linux, Mac)
    """
    
    @staticmethod
    def detect() -> str:
        """
        Detect the current runtime environment.
        
        Returns
        -------
        str
            One of: 'kaggle', 'colab', 'local'
        """
        # Check for Kaggle
        if EnvironmentDetector._is_kaggle():
            return 'kaggle'
        
        # Check for Google Colab
        if EnvironmentDetector._is_colab():
            return 'colab'
        
        # Default to local
        return 'local'
    
    @staticmethod
    def _is_kaggle() -> bool:
        """Check if running in Kaggle environment."""
        # Kaggle sets specific environment variables and paths
        kaggle_indicators = [
            os.path.exists('/kaggle/input'),
            os.path.exists('/kaggle/working'),
            'KAGGLE_KERNEL_RUN_TYPE' in os.environ,
            'KAGGLE_DATA_PROXY_TOKEN' in os.environ,
        ]
        return any(kaggle_indicators)
    
    @staticmethod
    def _is_colab() -> bool:
        """Check if running in Google Colab environment."""
        try:
            import google.colab
            return True
        except ImportError:
            pass
        
        # Additional Colab indicators
        colab_indicators = [
            os.path.exists('/content'),
            'COLAB_GPU' in os.environ,
            'COLAB_RELEASE_TAG' in os.environ,
        ]
        return any(colab_indicators)
    
    @staticmethod
    def get_system_info() -> Dict[str, str]:
        """
        Get system information for logging and reproducibility.
        
        Returns
        -------
        dict
            System information including OS, Python version, etc.
        """
        import sys
        
        info = {
            'environment': EnvironmentDetector.detect(),
            'platform': platform.platform(),
            'python_version': sys.version,
            'processor': platform.processor(),
            'machine': platform.machine(),
        }
        
        # Add GPU info if available
        try:
            import torch
            if torch.cuda.is_available():
                info['gpu'] = torch.cuda.get_device_name(0)
                info['cuda_version'] = torch.version.cuda
                info['gpu_count'] = torch.cuda.device_count()
            else:
                info['gpu'] = 'Not available'
        except ImportError:
            info['gpu'] = 'PyTorch not installed'
        
        return info


# =============================================================================
# PATH CONFIGURATIONS
# =============================================================================

@dataclass
class PathConfig:
    """
    Path configurations for different environments.
    
    This class handles all path-related settings and ensures
    directories exist when needed.
    """
    
    environment: str
    
    # Base paths (set based on environment)
    code_base: str = ""
    data_base: str = ""
    output_base: str = ""
    
    # Dataset-specific paths (relative to data_base)
    slopp_dir: str = "SLOPP"
    slopp_e_dir: str = "SLOPP-E"
    flopp_dir: str = "FLOPP"
    flopp_e_dir: str = "FLOPP-E"
    data_gov_dir: str = "Data_Gov"
    zenodo_dir: str = "Zenodo"
    openspecy_dir: str = "OpenSpecy"
    
    # Output subdirectories (relative to output_base)
    checkpoints_dir: str = "checkpoints"
    models_dir: str = "models"
    results_dir: str = "results"
    figures_dir: str = "figures"
    logs_dir: str = "logs"
    preprocessed_dir: str = "preprocessed_data"
    reports_dir: str = "reports"
    
    def __post_init__(self):
        """Set base paths based on environment after initialization."""
        self._set_base_paths()
    
    def _set_base_paths(self):
        """Set base paths according to the detected environment."""
        if self.environment == 'kaggle':
            # Kaggle: code from input dataset, data from input, output to working
            self.code_base = '/kaggle/input/datasets/kunalmanojgoyal/edi-ftir/microplastic_ftir'
            self.data_base = '/kaggle/input/datasets/kunalmanojgoyal/ftir-spectral-data/Final Dataset'
            self.output_base = '/kaggle/working'
            
        elif self.environment == 'colab':
            # Colab: typically in /content, can mount Google Drive
            self.code_base = '/content/microplastic_ftir'
            self.data_base = '/content/data'
            self.output_base = '/content/outputs'
            
            # Check if Google Drive is mounted (preferred for persistence)
            if os.path.exists('/content/drive/MyDrive'):
                self.data_base = '/content/drive/MyDrive/microplastic_ftir/data'
                self.output_base = '/content/drive/MyDrive/microplastic_ftir/outputs'
                
        else:  # local
            # Local: relative to current working directory
            cwd = Path.cwd()
            
            # Try to find project root (contains setup.py or microplastic_ftir folder)
            project_root = self._find_project_root(cwd)
            
            self.code_base = str(project_root / 'microplastic_ftir')
            self.data_base = str(project_root / 'data' / 'raw')
            self.output_base = str(project_root / 'outputs')
    
    def _find_project_root(self, start_path: Path) -> Path:
        """
        Find the project root directory.
        
        Looks for setup.py, pyproject.toml, or microplastic_ftir folder.
        """
        current = start_path
        
        for _ in range(10):  # Don't go up more than 10 levels
            if (current / 'setup.py').exists():
                return current
            if (current / 'pyproject.toml').exists():
                return current
            if (current / 'microplastic_ftir').is_dir():
                return current
            if current.parent == current:
                break
            current = current.parent
        
        # Fallback to start path
        return start_path
    
    # =========================================================================
    # FULL PATH PROPERTIES
    # =========================================================================
    
    @property
    def SLOPP_PATH(self) -> Path:
        """Full path to SLOPP dataset."""
        return Path(self.data_base) / self.slopp_dir
    
    @property
    def SLOPP_E_PATH(self) -> Path:
        """Full path to SLOPP-E dataset."""
        return Path(self.data_base) / self.slopp_e_dir
    
    @property
    def FLOPP_PATH(self) -> Path:
        """Full path to FLOPP dataset."""
        return Path(self.data_base) / self.flopp_dir
    
    @property
    def FLOPP_E_PATH(self) -> Path:
        """Full path to FLOPP-E dataset."""
        return Path(self.data_base) / self.flopp_e_dir
    
    @property
    def DATA_GOV_PATH(self) -> Path:
        """Full path to Data_Gov dataset."""
        return Path(self.data_base) / self.data_gov_dir
    
    @property
    def ZENODO_PATH(self) -> Path:
        """Full path to Zenodo dataset."""
        return Path(self.data_base) / self.zenodo_dir
    
    @property
    def OPENSPECY_PATH(self) -> Path:
        """Full path to OpenSpecy dataset."""
        return Path(self.data_base) / self.openspecy_dir
    
    @property
    def CHECKPOINTS_PATH(self) -> Path:
        """Full path to checkpoints directory."""
        return Path(self.output_base) / self.checkpoints_dir
    
    @property
    def MODELS_PATH(self) -> Path:
        """Full path to saved models directory."""
        return Path(self.output_base) / self.models_dir
    
    @property
    def RESULTS_PATH(self) -> Path:
        """Full path to results directory."""
        return Path(self.output_base) / self.results_dir
    
    @property
    def FIGURES_PATH(self) -> Path:
        """Full path to figures directory."""
        return Path(self.output_base) / self.figures_dir
    
    @property
    def LOGS_PATH(self) -> Path:
        """Full path to logs directory."""
        return Path(self.output_base) / self.logs_dir
    
    @property
    def PREPROCESSED_PATH(self) -> Path:
        """Full path to preprocessed data directory."""
        return Path(self.output_base) / self.preprocessed_dir
    
    @property
    def REPORTS_PATH(self) -> Path:
        """Full path to reports directory."""
        return Path(self.output_base) / self.reports_dir
    
    def create_directories(self):
        """Create all output directories if they don't exist."""
        directories = [
            self.CHECKPOINTS_PATH,
            self.MODELS_PATH,
            self.RESULTS_PATH,
            self.FIGURES_PATH,
            self.LOGS_PATH,
            self.PREPROCESSED_PATH,
            self.REPORTS_PATH,
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def validate_data_paths(self) -> Dict[str, bool]:
        """
        Validate that data directories exist.
        
        Returns
        -------
        dict
            Dictionary mapping dataset names to existence status.
        """
        return {
            'SLOPP': self.SLOPP_PATH.exists(),
            'SLOPP-E': self.SLOPP_E_PATH.exists(),
            'FLOPP': self.FLOPP_PATH.exists(),
            'FLOPP-E': self.FLOPP_E_PATH.exists(),
            'Data_Gov': self.DATA_GOV_PATH.exists(),
            'Zenodo': self.ZENODO_PATH.exists(),
            'OpenSpecy': self.OPENSPECY_PATH.exists(),
        }


# =============================================================================
# EXPERIMENT CONFIGURATION
# =============================================================================

@dataclass
class ExperimentConfig:
    """Configuration for experiment parameters."""
    
    # Random state for reproducibility
    random_state: int = 42
    
    # Cross-validation settings
    n_splits: int = 5
    n_outer_splits: int = 5  # For nested CV
    n_inner_splits: int = 3  # For nested CV
    
    # Train/val/test split ratios (for stratified split)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    # Few-shot fine-tuning ratios
    few_shot_ratios: Tuple[float, ...] = (0.05, 0.10, 0.20)
    
    # Hyperparameter tuning
    n_tuning_trials: int = 100  # Number of Optuna trials
    tuning_timeout: int = 3600  # Timeout in seconds (1 hour)
    
    # Bootstrap confidence intervals
    n_bootstrap_samples: int = 1000
    confidence_level: float = 0.95
    
    # Statistical significance
    alpha: float = 0.05  # Significance level
    
    # Primary metric for optimization
    primary_metric: str = 'macro_f1'
    
    # Metrics to compute
    metrics: Tuple[str, ...] = (
        'accuracy',
        'macro_f1',
        'weighted_f1',
        'precision_macro',
        'recall_macro',
        'roc_auc_ovr',
        'cohen_kappa',
    )


# =============================================================================
# SPECTRAL CONFIGURATION
# =============================================================================

@dataclass
class SpectralConfig:
    """Configuration for spectral data processing."""
    
    # Target wavenumber range (cm^-1)
    wavenumber_min: float = 400.0
    wavenumber_max: float = 4000.0
    
    # Target resolution (number of points after interpolation)
    # Common choices: 1000, 1800, 3600
    n_wavenumber_points: int = 1800
    
    # Interpolation method
    interpolation_method: str = 'linear'  # 'linear', 'cubic', 'nearest'
    
    # Value type standardization target
    target_value_type: str = 'absorbance'  # 'absorbance' or 'transmittance'
    
    # Transmittance to absorbance conversion
    # A = -log10(T/100) for %T, A = -log10(T) for 0-1 T
    transmittance_clip_min: float = 0.001  # Avoid log(0)
    
    # Outlier detection
    intensity_clip_min: float = -0.5  # Clip absorbance values
    intensity_clip_max: float = 4.0
    
    # Wavenumber validation tolerance
    wavenumber_tolerance: float = 0.1  # cm^-1


# =============================================================================
# PREPROCESSING CONFIGURATION
# =============================================================================

@dataclass
class PreprocessingConfig:
    """Configuration for preprocessing techniques and ablation study."""
    
    # =========================================================================
    # Baseline Correction Settings
    # =========================================================================
    
    # Polynomial baseline
    polynomial_degree: int = 2
    
    # Rubberband baseline
    rubberband_n_segments: int = 100
    
    # Asymmetric Least Squares (ALS)
    als_lam: float = 1e6  # Smoothness parameter
    als_p: float = 0.01   # Asymmetry parameter
    als_n_iter: int = 10
    
    # =========================================================================
    # Smoothing Settings
    # =========================================================================
    
    # Savitzky-Golay filter
    savgol_window_lengths: Tuple[int, ...] = (5, 11, 21)
    savgol_polyorder: int = 2
    
    # =========================================================================
    # Derivative Settings
    # =========================================================================
    
    derivative_orders: Tuple[int, ...] = (1, 2)
    derivative_window: int = 11
    derivative_polyorder: int = 2
    
    # =========================================================================
    # Normalization Settings
    # =========================================================================
    
    # Min-Max normalization range
    minmax_range: Tuple[float, float] = (0.0, 1.0)
    
    # =========================================================================
    # Ablation Study Settings
    # =========================================================================
    
    # Techniques to evaluate
    baseline_methods: Tuple[str, ...] = (
        'none',
        'polynomial',
        'rubberband',
        'als',
    )
    
    smoothing_methods: Tuple[str, ...] = (
        'none',
        'savgol_5',
        'savgol_11',
        'savgol_21',
    )
    
    derivative_methods: Tuple[str, ...] = (
        'none',
        'first_derivative',
        'second_derivative',
    )
    
    normalization_methods: Tuple[str, ...] = (
        'none',
        'minmax',
        'snv',  # Standard Normal Variate
        'vector',  # L2 normalization
        'area',  # Area normalization
    )
    
    # Maximum pipeline depth for exhaustive search
    max_pipeline_depth: int = 3
    
    # Evaluation model for preprocessing selection
    ablation_model: str = 'random_forest'


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration for machine learning models."""
    
    # =========================================================================
    # Models to Train
    # =========================================================================
    
    traditional_models: Tuple[str, ...] = (
        'random_forest',
        'svm_rbf',
        'svm_linear',
        'xgboost',
        'lightgbm',
        'decision_tree',  # Baseline
    )
    
    deep_learning_models: Tuple[str, ...] = (
        'cnn_1d',
        'se_cnn',  # Squeeze-and-Excitation CNN
    )
    
    # =========================================================================
    # Traditional Model Defaults
    # =========================================================================
    
    # Random Forest
    rf_n_estimators: int = 200
    rf_max_depth: Optional[int] = None
    rf_min_samples_split: int = 2
    rf_min_samples_leaf: int = 1
    rf_n_jobs: int = -1
    
    # SVM
    svm_C: float = 1.0
    svm_gamma: str = 'scale'
    svm_kernel: str = 'rbf'
    
    # XGBoost
    xgb_n_estimators: int = 200
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.1
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8
    
    # LightGBM
    lgb_n_estimators: int = 200
    lgb_max_depth: int = -1
    lgb_learning_rate: float = 0.1
    lgb_num_leaves: int = 31
    
    # =========================================================================
    # Deep Learning Defaults
    # =========================================================================
    
    # Training settings
    dl_epochs: int = 100
    dl_batch_size: int = 32
    dl_learning_rate: float = 0.001
    dl_weight_decay: float = 1e-4
    dl_patience: int = 15  # Early stopping patience
    
    # Architecture settings
    cnn_filters: Tuple[int, ...] = (32, 64, 128)
    cnn_kernel_sizes: Tuple[int, ...] = (7, 5, 3)
    cnn_dropout: float = 0.3
    
    # SE block settings
    se_reduction_ratio: int = 16
    
    # Optimizer
    optimizer: str = 'adam'  # 'adam', 'adamw', 'sgd'
    
    # Learning rate scheduler
    scheduler: str = 'reduce_on_plateau'  # 'reduce_on_plateau', 'cosine', 'step'
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5


# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

@dataclass
class LoggingConfig:
    """Configuration for logging."""
    
    # Log level
    level: str = 'INFO'  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    
    # Log format
    format: str = '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s'
    date_format: str = '%Y-%m-%d %H:%M:%S'
    
    # File logging
    log_to_file: bool = True
    log_filename: str = 'experiment.log'
    
    # Console logging
    log_to_console: bool = True
    use_colors: bool = True
    
    # Rich console (pretty printing)
    use_rich: bool = True
    
    # Progress bars
    show_progress: bool = True


# =============================================================================
# MAIN CONFIGURATION CLASS
# =============================================================================

class Config:
    """
    Main configuration class that combines all configuration components.
    
    This is the primary interface for accessing configuration throughout
    the project. It automatically detects the environment and sets up
    appropriate paths.
    
    Parameters
    ----------
    environment : str, optional
        Override environment detection. One of: 'kaggle', 'colab', 'local'.
        If None, environment is auto-detected.
    config_file : str, optional
        Path to a JSON configuration file to load.
    **kwargs
        Additional configuration overrides.
    
    Attributes
    ----------
    environment : str
        Detected or specified environment.
    paths : PathConfig
        Path configurations.
    experiment : ExperimentConfig
        Experiment parameters.
    spectral : SpectralConfig
        Spectral processing settings.
    preprocessing : PreprocessingConfig
        Preprocessing settings.
    model : ModelConfig
        Model configurations.
    logging : LoggingConfig
        Logging settings.
    
    Examples
    --------
    >>> # Auto-detect environment
    >>> config = Config()
    >>> print(config.environment)
    'local'
    
    >>> # Override environment
    >>> config = Config(environment='kaggle')
    
    >>> # Access paths
    >>> print(config.DATA_DIR)
    >>> print(config.paths.SLOPP_PATH)
    
    >>> # Access experiment parameters
    >>> print(config.RANDOM_STATE)
    >>> print(config.experiment.n_splits)
    """
    
    def __init__(
        self,
        environment: Optional[str] = None,
        config_file: Optional[str] = None,
        **kwargs
    ):
        # Detect or set environment
        if environment is None:
            self.environment = EnvironmentDetector.detect()
        else:
            if environment not in ['kaggle', 'colab', 'local']:
                raise ValueError(
                    f"Invalid environment: {environment}. "
                    f"Must be one of: 'kaggle', 'colab', 'local'"
                )
            self.environment = environment
        
        # Initialize component configurations
        self.paths = PathConfig(environment=self.environment)
        self.experiment = ExperimentConfig()
        self.spectral = SpectralConfig()
        self.preprocessing = PreprocessingConfig()
        self.model = ModelConfig()
        self.logging = LoggingConfig()
        
        # System information
        self.system_info = EnvironmentDetector.get_system_info()
        
        # Timestamp for this configuration
        self.created_at = datetime.now().isoformat()
        
        # Load from file if specified
        if config_file is not None:
            self.load_from_file(config_file)
        
        # Apply any kwargs overrides
        self._apply_overrides(kwargs)
        
        # Create output directories
        self.paths.create_directories()
    
    def _apply_overrides(self, overrides: Dict[str, Any]):
        """Apply configuration overrides from kwargs."""
        for key, value in overrides.items():
            # Check each component for the attribute
            for component_name in ['experiment', 'spectral', 'preprocessing', 'model', 'logging']:
                component = getattr(self, component_name)
                if hasattr(component, key):
                    setattr(component, key, value)
                    break
            else:
                # Check paths
                if hasattr(self.paths, key):
                    setattr(self.paths, key, value)
                else:
                    warnings.warn(f"Unknown configuration key: {key}")
    
    # =========================================================================
    # CONVENIENCE PROPERTIES (for quick access)
    # =========================================================================
    
    @property
    def RANDOM_STATE(self) -> int:
        """Random state for reproducibility."""
        return self.experiment.random_state
    
    @property
    def N_SPLITS(self) -> int:
        """Number of cross-validation splits."""
        return self.experiment.n_splits
    
    @property
    def DATA_DIR(self) -> Path:
        """Base data directory."""
        return Path(self.paths.data_base)
    
    @property
    def OUTPUT_DIR(self) -> Path:
        """Base output directory."""
        return Path(self.paths.output_base)
    
    @property
    def CHECKPOINTS_DIR(self) -> Path:
        """Checkpoints directory."""
        return self.paths.CHECKPOINTS_PATH
    
    @property
    def MODELS_DIR(self) -> Path:
        """Models directory."""
        return self.paths.MODELS_PATH
    
    @property
    def RESULTS_DIR(self) -> Path:
        """Results directory."""
        return self.paths.RESULTS_PATH
    
    @property
    def FIGURES_DIR(self) -> Path:
        """Figures directory."""
        return self.paths.FIGURES_PATH
    
    @property
    def USE_GPU(self) -> bool:
        """Check if GPU is available."""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    @property
    def DEVICE(self) -> str:
        """Get the device string for PyTorch."""
        return 'cuda' if self.USE_GPU else 'cpu'
    
    # =========================================================================
    # SERIALIZATION
    # =========================================================================
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.
        
        Returns
        -------
        dict
            Configuration as nested dictionary.
        """
        return {
            'environment': self.environment,
            'created_at': self.created_at,
            'system_info': self.system_info,
            'paths': {
                'data_base': self.paths.data_base,
                'output_base': self.paths.output_base,
                'code_base': self.paths.code_base,
            },
            'experiment': asdict(self.experiment),
            'spectral': asdict(self.spectral),
            'preprocessing': asdict(self.preprocessing),
            'model': asdict(self.model),
            'logging': asdict(self.logging),
        }
    
    def save_to_file(self, filepath: Optional[str] = None) -> str:
        """
        Save configuration to JSON file.
        
        Parameters
        ----------
        filepath : str, optional
            Path to save file. If None, saves to output directory.
        
        Returns
        -------
        str
            Path to saved file.
        """
        if filepath is None:
            filepath = self.paths.RESULTS_PATH / 'config.json'
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        
        return str(filepath)
    
    def load_from_file(self, filepath: str):
        """
        Load configuration from JSON file.
        
        Parameters
        ----------
        filepath : str
            Path to configuration file.
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        
        # Apply loaded configurations
        if 'experiment' in config_dict:
            for key, value in config_dict['experiment'].items():
                if hasattr(self.experiment, key):
                    setattr(self.experiment, key, value)
        
        if 'spectral' in config_dict:
            for key, value in config_dict['spectral'].items():
                if hasattr(self.spectral, key):
                    setattr(self.spectral, key, value)
        
        if 'preprocessing' in config_dict:
            for key, value in config_dict['preprocessing'].items():
                if hasattr(self.preprocessing, key):
                    setattr(self.preprocessing, key, value)
        
        if 'model' in config_dict:
            for key, value in config_dict['model'].items():
                if hasattr(self.model, key):
                    setattr(self.model, key, value)
    
    # =========================================================================
    # VALIDATION
    # =========================================================================
    
    def validate(self) -> Dict[str, List[str]]:
        """
        Validate configuration and return any issues.
        
        Returns
        -------
        dict
            Dictionary with 'errors' and 'warnings' lists.
        """
        errors = []
        warnings_list = []
        
        # Check data paths
        path_status = self.paths.validate_data_paths()
        missing_datasets = [name for name, exists in path_status.items() if not exists]
        
        if missing_datasets:
            warnings_list.append(
                f"Missing dataset directories: {', '.join(missing_datasets)}"
            )
        
        # Check split ratios
        total_ratio = (
            self.experiment.train_ratio + 
            self.experiment.val_ratio + 
            self.experiment.test_ratio
        )
        if abs(total_ratio - 1.0) > 0.001:
            errors.append(
                f"Train/val/test ratios must sum to 1.0, got {total_ratio}"
            )
        
        # Check spectral configuration
        if self.spectral.wavenumber_min >= self.spectral.wavenumber_max:
            errors.append(
                "wavenumber_min must be less than wavenumber_max"
            )
        
        # Check model configuration
        if self.model.dl_patience > self.model.dl_epochs:
            warnings_list.append(
                "Early stopping patience exceeds number of epochs"
            )
        
        return {
            'errors': errors,
            'warnings': warnings_list,
        }
    
    # =========================================================================
    # DISPLAY
    # =========================================================================
    
    def __repr__(self) -> str:
        return (
            f"Config(\n"
            f"  environment='{self.environment}',\n"
            f"  data_dir='{self.DATA_DIR}',\n"
            f"  output_dir='{self.OUTPUT_DIR}',\n"
            f"  random_state={self.RANDOM_STATE},\n"
            f"  use_gpu={self.USE_GPU}\n"
            f")"
        )
    
    def print_summary(self):
        """Print a formatted summary of the configuration."""
        try:
            from rich.console import Console
            from rich.table import Table
            from rich.panel import Panel
            
            console = Console()
            
            # Environment info
            console.print(Panel(
                f"[bold blue]Environment:[/] {self.environment}\n"
                f"[bold blue]GPU Available:[/] {self.USE_GPU}\n"
                f"[bold blue]Device:[/] {self.DEVICE}",
                title="System Information"
            ))
            
            # Paths table
            paths_table = Table(title="Paths")
            paths_table.add_column("Name", style="cyan")
            paths_table.add_column("Path", style="green")
            paths_table.add_column("Exists", style="yellow")
            
            paths_table.add_row("Data", str(self.DATA_DIR), str(self.DATA_DIR.exists()))
            paths_table.add_row("Output", str(self.OUTPUT_DIR), str(self.OUTPUT_DIR.exists()))
            paths_table.add_row("Checkpoints", str(self.CHECKPOINTS_DIR), str(self.CHECKPOINTS_DIR.exists()))
            
            console.print(paths_table)
            
            # Dataset status
            dataset_table = Table(title="Dataset Status")
            dataset_table.add_column("Dataset", style="cyan")
            dataset_table.add_column("Path", style="green")
            dataset_table.add_column("Found", style="yellow")
            
            path_status = self.paths.validate_data_paths()
            for name, exists in path_status.items():
                status = "✓" if exists else "✗"
                dataset_table.add_row(name, str(getattr(self.paths, f"{name.replace('-', '_').upper()}_PATH", "N/A")), status)
            
            console.print(dataset_table)
            
        except ImportError:
            # Fallback to simple print
            print(self)
            print("\nDataset Status:")
            for name, exists in self.paths.validate_data_paths().items():
                status = "Found" if exists else "Missing"
                print(f"  {name}: {status}")


# =============================================================================
# MODULE-LEVEL FUNCTIONS
# =============================================================================

# Global config instance (lazily initialized)
_global_config: Optional[Config] = None


def get_config(environment: Optional[str] = None, **kwargs) -> Config:
    """
    Get or create the global configuration instance.
    
    This function provides a singleton-like access to configuration,
    ensuring consistent settings throughout the project.
    
    Parameters
    ----------
    environment : str, optional
        Override environment detection.
    **kwargs
        Additional configuration overrides.
    
    Returns
    -------
    Config
        Configuration instance.
    
    Examples
    --------
    >>> config = get_config()
    >>> print(config.RANDOM_STATE)
    42
    """
    global _global_config
    
    if _global_config is None:
        _global_config = Config(environment=environment, **kwargs)
    
    return _global_config


def reset_config():
    """Reset the global configuration instance."""
    global _global_config
    _global_config = None


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    # Test configuration
    print("Testing Configuration Module...")
    print("=" * 60)
    
    # Create config
    config = Config()
    
    # Print summary
    config.print_summary()
    
    # Validate
    validation = config.validate()
    if validation['errors']:
        print("\nErrors:")
        for error in validation['errors']:
            print(f"  ✗ {error}")
    
    if validation['warnings']:
        print("\nWarnings:")
        for warning in validation['warnings']:
            print(f"  ⚠ {warning}")
    
    # Save config
    saved_path = config.save_to_file()
    print(f"\nConfiguration saved to: {saved_path}")