#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Setup script for microplastic_ftir package.

This allows the package to be installed in development mode:
    pip install -e .

Which makes imports work seamlessly across all environments.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file for long description
this_directory = Path(__file__).parent
long_description = ""
readme_path = this_directory / "README.md"
if readme_path.exists():
    long_description = readme_path.read_text(encoding="utf-8")

# Read requirements
requirements = []
requirements_path = this_directory / "requirements.txt"
if requirements_path.exists():
    with open(requirements_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # Skip comments and empty lines
            if line and not line.startswith("#"):
                # Remove version constraints with platform markers for simplicity
                if ";" in line:
                    line = line.split(";")[0].strip()
                requirements.append(line)

setup(
    name="microplastic_ftir",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Cross-Dataset Generalization and Domain-Shift Evaluation for FTIR-Based Microplastic Identification Using Machine Learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/microplastic_ftir",
    
    # Automatically find all packages
    packages=find_packages(exclude=["tests", "tests.*", "docs", "docs.*"]),
    
    # Package data (non-Python files to include)
    package_data={
        "microplastic_ftir": [
            "*.yaml",
            "*.json",
        ],
    },
    
    # Dependencies
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0",
        "xgboost>=1.5.0",
        "torch>=1.10.0",
        "optuna>=3.0.0",
        "shap>=0.41.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "tqdm>=4.62.0",
        "pyyaml>=6.0",
        "joblib>=1.1.0",
        "rich>=12.0.0",
    ],
    
    # Optional dependencies
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "mypy>=0.950",
            "black>=22.0.0",
            "flake8>=4.0.0",
        ],
        "rdata": [
            "pyreadr>=0.4.0",
        ],
        "full": [
            "BaselineRemoval>=0.2.0",
            "pyreadr>=0.4.0",
            "pingouin>=0.5.0",
            "plotly>=5.5.0",
            "captum>=0.5.0",
        ],
    },
    
    # Python version requirement
    python_requires=">=3.8",
    
    # Entry points for command-line scripts
    entry_points={
        "console_scripts": [
            "mp-ftir=microplastic_ftir.main:main",
        ],
    },
    
    # Classifiers for PyPI
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Operating System :: OS Independent",
    ],
    
    # Keywords for searchability
    keywords=[
        "microplastics",
        "FTIR",
        "spectroscopy",
        "machine learning",
        "deep learning",
        "polymer identification",
        "environmental science",
    ],
)