#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Microplastic FTIR Classification Package
=========================================

A comprehensive machine learning framework for FTIR-based microplastic
identification with cross-dataset generalization and domain-shift evaluation.

This package provides:
    - Multi-format FTIR spectral data loading and harmonization
    - Systematic preprocessing pipeline evaluation
    - Traditional ML and deep learning models
    - Hyperparameter tuning with Optuna
    - Cross-dataset (LODO) and domain-shift evaluation
    - Model interpretation (SHAP, attention visualization)
    - Few-shot domain adaptation
    - Failure analysis and error taxonomy

Example Usage:
--------------
    >>> from microplastic_ftir import main
    >>> main()  # Interactive mode with rerun prompt
    
    >>> # Or programmatic usage:
    >>> from microplastic_ftir.config import Config
    >>> from microplastic_ftir.session_manager import SessionManager
    >>> from microplastic_ftir.data.loader import DataLoader
    >>> 
    >>> config = Config()
    >>> session = SessionManager(config, rerun='n')
    >>> loader = DataLoader(config)
    >>> data = loader.load_all_datasets()

Author: Your Name
Version: 1.0.0
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"
__license__ = "MIT"

# =============================================================================
# PACKAGE-LEVEL IMPORTS
# =============================================================================

# Import main entry point
from microplastic_ftir.main import main

# Import key classes for convenient access
from microplastic_ftir.config import Config, get_config

# Import session manager
from microplastic_ftir.session_manager import SessionManager

# =============================================================================
# MODULE-LEVEL ATTRIBUTES
# =============================================================================

# List of all public objects
__all__ = [
    # Version info
    "__version__",
    "__author__",
    "__email__",
    "__license__",
    # Main entry point
    "main",
    # Core classes
    "Config",
    "get_config",
    "SessionManager",
]

# =============================================================================
# PACKAGE INITIALIZATION
# =============================================================================

def _check_dependencies():
    """
    Check if critical dependencies are available.
    Provides helpful error messages if something is missing.
    """
    missing = []
    
    critical_packages = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("sklearn", "scikit-learn"),
        ("torch", "torch"),
        ("optuna", "optuna"),
    ]
    
    for import_name, package_name in critical_packages:
        try:
            __import__(import_name)
        except ImportError:
            missing.append(package_name)
    
    if missing:
        import warnings
        warnings.warn(
            f"Missing critical dependencies: {', '.join(missing)}. "
            f"Please run: pip install {' '.join(missing)}",
            ImportWarning
        )

# Run dependency check on import (but don't fail)
try:
    _check_dependencies()
except Exception:
    pass  # Silently continue if check fails

# =============================================================================
# ENVIRONMENT DETECTION (for convenient access)
# =============================================================================

def get_environment():
    """
    Detect and return the current runtime environment.
    
    Returns
    -------
    str
        One of: 'kaggle', 'colab', 'local'
    
    Example
    -------
    >>> from microplastic_ftir import get_environment
    >>> env = get_environment()
    >>> print(f"Running in: {env}")
    """
    import os
    
    # Check for Kaggle
    if os.path.exists('/kaggle/input'):
        return 'kaggle'
    
    # Check for Google Colab
    try:
        import google.colab
        return 'colab'
    except ImportError:
        pass
    
    # Default to local
    return 'local'

__all__.append("get_environment")

# =============================================================================
# QUICK START HELPERS
# =============================================================================

def quick_start(rerun='ask'):
    """
    Quick start function for interactive use.
    
    Parameters
    ----------
    rerun : str
        'y' to rerun everything, 'n' to resume, 'ask' to prompt user
    
    Returns
    -------
    tuple
        (config, session, loader) - Ready-to-use objects
    
    Example
    -------
    >>> from microplastic_ftir import quick_start
    >>> config, session, loader = quick_start(rerun='n')
    >>> data = loader.load_all_datasets()
    """
    from microplastic_ftir.config import Config
    from microplastic_ftir.session_manager import SessionManager
    from microplastic_ftir.data.loader import DataLoader
    
    config = Config()
    session = SessionManager(config, rerun=rerun)
    loader = DataLoader(config)
    
    return config, session, loader

__all__.append("quick_start")

# =============================================================================
# PRINT BANNER ON IMPORT (optional, can be disabled)
# =============================================================================

def _print_banner():
    """Print a welcome banner (only in interactive mode)."""
    import sys
    
    # Only print in interactive mode
    if hasattr(sys, 'ps1') or 'ipykernel' in sys.modules:
        print(f"""
╔═══════════════════════════════════════════════════════════════════╗
║           MICROPLASTIC FTIR CLASSIFICATION FRAMEWORK              ║
║                        Version {__version__}                      ║
╠═══════════════════════════════════════════════════════════════════╣
║  Environment: {get_environment():<52}                             ║
║  Use main() to start or quick_start() for interactive setup       ║
╚═══════════════════════════════════════════════════════════════════╝
""")

# Uncomment to enable banner on import:
# _print_banner()