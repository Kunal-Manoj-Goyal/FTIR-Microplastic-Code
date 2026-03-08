#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data Package for Microplastic FTIR Classification
===================================================

Handles all data-related operations:
    - dataset_configs: Per-dataset structural metadata and parsing rules
    - loader: Multi-format data loading (txt, csv, dpt, RData)
    - harmonizer: Spectral harmonization (interpolation, unit conversion, label mapping)
    - splitter: Train/val/test splitting strategies (Stratified, LODO, Domain-Shift)

Typical Pipeline:
    1. DataLoader reads raw files using dataset_configs
    2. DataHarmonizer standardizes wavenumber grids, units, and labels
    3. DataSplitter creates evaluation-ready splits

Usage:
------
    >>> from microplastic_ftir.data import DataLoader, DataHarmonizer, DataSplitter
    >>>
    >>> loader = DataLoader(config)
    >>> raw_datasets = loader.load_all_datasets()
    >>>
    >>> harmonizer = DataHarmonizer(config)
    >>> master_df = harmonizer.harmonize(raw_datasets)
    >>>
    >>> splitter = DataSplitter(config)
    >>> splits = splitter.stratified_split(master_df)
"""

from microplastic_ftir.data.dataset_configs import (
    DatasetConfig,
    get_dataset_config,
    get_all_dataset_configs,
    LABEL_HARMONIZATION_MAP,
    STANDARD_POLYMER_CLASSES,
)

from microplastic_ftir.data.loader import DataLoader

from microplastic_ftir.data.harmonizer import DataHarmonizer

from microplastic_ftir.data.splitter import DataSplitter

__all__ = [
    # Dataset configurations
    "DatasetConfig",
    "get_dataset_config",
    "get_all_dataset_configs",
    "LABEL_HARMONIZATION_MAP",
    "STANDARD_POLYMER_CLASSES",
    # Loading
    "DataLoader",
    # Harmonization
    "DataHarmonizer",
    # Splitting
    "DataSplitter",
]