#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Dataset Configuration Definitions
===================================

Centralised metadata for every dataset source.  Each ``DatasetConfig``
describes the structural quirks of a dataset so the generic ``DataLoader``
can parse it without hard-coded conditionals scattered through the code.

Covered Datasets:
    - SLOPP        (pristine,  folder-of-txt,  space-delimited)
    - SLOPP-E      (weathered, folder-of-txt,  space-delimited)
    - FLOPP        (pristine,  folder-of-csv,  comma-delimited, %T)
    - FLOPP-E      (weathered, folder-of-csv,  comma-delimited, %T)
    - Data_Gov     (mixed,     folder-of-dpt,  comma-delimited)
    - Zenodo_C4    (pristine,  wide-csv,       %T)
    - Zenodo_C8    (pristine,  wide-csv,       %T)
    - OpenSpecy    (mixed,     RData long-fmt,  join on SampleName)

Additionally defines:
    - ``LABEL_HARMONIZATION_MAP``:  maps every known raw label variant
      to a canonical polymer name.
    - ``STANDARD_POLYMER_CLASSES``: the final set of target classes.

Usage:
------
    >>> from microplastic_ftir.data.dataset_configs import (
    ...     get_dataset_config, get_all_dataset_configs,
    ... )
    >>> cfg = get_dataset_config('SLOPP')
    >>> print(cfg.file_extension, cfg.structure_type)
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum


# =============================================================================
# ENUMS
# =============================================================================

class StructureType(Enum):
    """How files / samples are organised on disk."""
    FOLDER_PER_CLASS = "folder_per_class"   # subfolders = class labels
    WIDE_CSV         = "wide_csv"           # one big csv, rows = samples
    RDATA_LONG       = "rdata_long"         # RData in long format


class ValueType(Enum):
    """What the y-axis represents in the raw data."""
    ABSORBANCE    = "absorbance"
    TRANSMITTANCE = "transmittance"
    UNKNOWN       = "unknown"


class WeatheringStatus(Enum):
    """Pristine vs. environmentally weathered."""
    PRISTINE  = "pristine"
    WEATHERED = "weathered"
    MIXED     = "mixed"
    UNKNOWN   = "unknown"


# =============================================================================
# DATASET CONFIG DATACLASS
# =============================================================================

@dataclass
class DatasetConfig:
    """
    Structural metadata for a single dataset source.

    This tells the ``DataLoader`` *how* to parse the raw files without
    any dataset-specific ``if/elif`` blocks.
    """
    name: str
    dir_name: str
    structure_type: StructureType
    file_extension: str = ".txt"
    value_type: ValueType = ValueType.ABSORBANCE
    weathering: WeatheringStatus = WeatheringStatus.PRISTINE
    has_header: bool = False
    delimiter: str = ","
    wavenumber_col: object = 0          # int index or str name
    intensity_col: object = 1           # int index or str name
    skip_rows: int = 0
    encoding: str = "utf-8"

    # Wide-CSV specific (Zenodo)
    metadata_cols: List[str] = field(default_factory=list)

    # RData specific (OpenSpecy)
    rdata_library_file: str = ""
    rdata_metadata_file: str = ""
    rdata_join_key: str = ""
    rdata_library_cols: Dict[str, str] = field(default_factory=dict)
    rdata_metadata_label_col: str = ""
    rdata_group_col: str = ""

    notes: str = ""

    def __post_init__(self):
        if isinstance(self.structure_type, str):
            self.structure_type = StructureType(self.structure_type)
        if isinstance(self.value_type, str):
            self.value_type = ValueType(self.value_type)
        if isinstance(self.weathering, str):
            self.weathering = WeatheringStatus(self.weathering)


# =============================================================================
# LABEL HARMONIZATION
# =============================================================================

# Maps *every* known raw label variant → canonical polymer name.
LABEL_HARMONIZATION_MAP: Dict[str, str] = {

    # ---- Polyethylene -------------------------------------------------------
    'PE':                              'PE',
    'pe':                              'PE',
    'Polyethylene':                    'PE',
    'polyethylene':                    'PE',
    'HDPE':                            'PE',
    'LDPE':                            'PE',
    'LLDPE':                           'PE',
    'hdpe':                            'PE',
    'ldpe':                            'PE',
    'High Density Polyethylene':       'PE',
    'Low Density Polyethylene':        'PE',
    'High-Density Polyethylene':       'PE',
    'Low-Density Polyethylene':        'PE',
    'PE-HD':                           'PE',
    'PE-LD':                           'PE',
    'PE-LLD':                          'PE',
    '[PE] Polyethylene':               'PE',

    # ---- Polypropylene ------------------------------------------------------
    'PP':                              'PP',
    'pp':                              'PP',
    'Polypropylene':                   'PP',
    'polypropylene':                   'PP',
    'PP-homo':                         'PP',
    'PP-co':                           'PP',
    'Isotactic Polypropylene':         'PP',
    '[PP] Polypropylene':              'PP',

    # ---- Polystyrene --------------------------------------------------------
    'PS':                              'PS',
    'ps':                              'PS',
    'Polystyrene':                     'PS',
    'polystyrene':                     'PS',
    'EPS':                             'PS',
    'Expanded Polystyrene':            'PS',
    'HIPS':                            'PS',
    'GPPS':                            'PS',
    '[PS] Polystyrene':                'PS',

    # ---- PET ----------------------------------------------------------------
    'PET':                             'PET',
    'pet':                             'PET',
    'Polyester':                       'PET',
    'polyester':                       'PET',
    'Poly(ethylene terephthalate)':    'PET',
    'Polyethylene Terephthalate':      'PET',
    'PETE':                            'PET',
    '[PETE] Polyethylene Terephthalate': 'PET',
    '[PET] Polyethylene Terephthalate':  'PET',
    'Polybutylene Terephthalate':      'PET',  # PBT -> PET family

    # ---- PVC ----------------------------------------------------------------
    'PVC':                             'PVC',
    'pvc':                             'PVC',
    'Polyvinyl chloride':              'PVC',
    'Polyvinyl Chloride':              'PVC',
    'Poly(vinyl chloride)':            'PVC',
    'polyvinyl chloride':              'PVC',
    'PVC-P':                           'PVC',
    'PVC-U':                           'PVC',
    '[PVC] Polyvinyl Chloride':        'PVC',

    # ---- Polyamide (Nylon) --------------------------------------------------
    'PA':                              'PA',
    'pa':                              'PA',
    'Polyamide':                       'PA',
    'polyamide':                       'PA',
    'Nylon':                           'PA',
    'nylon':                           'PA',
    'Nylon 6':                         'PA',
    'Nylon 66':                        'PA',
    'Nylon-6':                         'PA',
    'Nylon-6,6':                       'PA',
    'PA6':                             'PA',
    'PA66':                            'PA',
    'PA-6':                            'PA',
    'PA-66':                           'PA',
    'PA 6':                            'PA',
    'PA 66':                           'PA',
    'PA 6,6':                          'PA',

    # ---- PMMA ---------------------------------------------------------------
    'PMMA':                            'PMMA',
    'pmma':                            'PMMA',
    'Poly(methyl methacrylate)':       'PMMA',
    'Polymethyl methacrylate':         'PMMA',
    'Polymethyl Methacrylate':         'PMMA',
    'Acrylic':                         'PMMA',
    'acrylic':                         'PMMA',
    'AC':                              'PMMA',   # FLOPP abbreviation

    # ---- ABS ----------------------------------------------------------------
    'ABS':                             'ABS',
    'abs':                             'ABS',
    'Acrylonitrile Butadiene Styrene': 'ABS',
    'Acrylonitrile butadiene styrene': 'ABS',
    '[ABS] Acrylonitrile Butadiene Styrene': 'ABS',

    # ---- Polycarbonate ------------------------------------------------------
    'PC':                              'PC',
    'pc':                              'PC',
    'Polycarbonate':                   'PC',
    'polycarbonate':                   'PC',
    '[PC] Polycarbonate':              'PC',
    'Polyethylene Terephthalate-co-Polycarbonate': 'PC',

    # ---- Polyurethane -------------------------------------------------------
    'PU':                              'PU',
    'pu':                              'PU',
    'Polyurethane':                    'PU',
    'polyurethane':                    'PU',
    'PUR':                             'PU',
    '[PU] Polyurethane':               'PU',

    # ---- Cellulose / Rayon --------------------------------------------------
    'Cellulose':                       'Cellulose',
    'cellulose':                       'Cellulose',
    'Rayon':                           'Cellulose',
    'rayon':                           'Cellulose',
    'Cellophane':                      'Cellulose',
    'Cotton':                          'Cellulose',
    'cotton':                          'Cellulose',
    'Cellulose Acetate':               'Cellulose',
    'CA':                              'Cellulose',   # FLOPP-E abbreviation
    'CE':                              'Cellulose',   # FLOPP-E abbreviation
    'CO':                              'Cellulose',   # FLOPP cotton
    'Dyed Cellulose':                  'Cellulose',

    # ---- Rubber / Silicone --------------------------------------------------
    'Rubber':                          'Rubber',
    'rubber':                          'Rubber',
    'Natural Rubber':                  'Rubber',
    'Synthetic Rubber':                'Rubber',
    'SBR':                             'Rubber',
    'NBR':                             'Rubber',
    'EPDM':                            'Rubber',
    'CR':                              'Rubber',
    'R':                               'Rubber',    # FLOPP abbreviation
    'SR':                              'Rubber',    # FLOPP-E abbreviation
    'Silicone':                        'Rubber',    # grouping with rubber
    'silicone':                        'Rubber',
    'PDMS':                            'Rubber',

    # ---- EVA / PEVA ---------------------------------------------------------
    'EVA':                             'EVA',
    'Ethylene-vinyl acetate':          'EVA',
    'Ethylene vinyl acetate':          'EVA',
    'PEVA':                            'EVA',   # FLOPP abbreviation
    'Polyethylene Vinyl Acetate':      'EVA',
    'EAA':                             'EVA',   # Ethylene acrylic acid - similar

    # ---- PLA ----------------------------------------------------------------
    'PLA':                             'PLA',
    'pla':                             'PLA',
    'Polylactic acid':                 'PLA',
    'Poly(lactic acid)':               'PLA',
    'Polylactic Acid':                 'PLA',
    '[PLA] Polylactic Acid':           'PLA',
    'PEA':                             'PLA',   # FLOPP — likely PLA variant

    # ---- PTFE (Teflon) ------------------------------------------------------
    'PTFE':                            'PTFE',
    'ptfe':                            'PTFE',
    'Teflon':                          'PTFE',
    'Polytetrafluoroethylene':         'PTFE',

    # ---- Polyoxymethylene ---------------------------------------------------
    'POM':                             'POM',
    'Polyoxymethylene':                'POM',
    'Acetal':                          'POM',
    'Delrin':                          'POM',

    # ---- Epoxy --------------------------------------------------------------
    'Epoxy':                           'Epoxy',
    'epoxy':                           'Epoxy',
    'Epoxy resin':                     'Epoxy',

    # ---- Alkyd --------------------------------------------------------------
    'Alkyd':                           'Alkyd',
    'alkyd':                           'Alkyd',
    'Alkyd resin':                     'Alkyd',

    # ---- Data_Gov special cases ---------------------------------------------
    'Straws':                          'Other',  # ambiguous polymer

    # ---- Polyethylene-co-Polypropylene --------------------------------------
    'Polyethylene-co-Polypropylene':   'PE',  # copolymer → PE
}

# The final target classes used for classification.
STANDARD_POLYMER_CLASSES: List[str] = [
    'PE',
    'PP',
    'PS',
    'PET',
    'PVC',
    'PA',
    'PMMA',
    'ABS',
    'PC',
    'PU',
    'Cellulose',
    'Rubber',
    'EVA',
    'PLA',
]

# Minimum number of samples a class must have to be retained
MIN_CLASS_SAMPLES: int = 10


# =============================================================================
# PER-DATASET CONFIGURATIONS
# =============================================================================

_DATASET_CONFIGS: Dict[str, DatasetConfig] = {

    # ----- SLOPP (pristine, folder of .txt, space-delimited) ----------------
    'SLOPP': DatasetConfig(
        name='SLOPP',
        dir_name='SLOPP',
        structure_type=StructureType.FOLDER_PER_CLASS,
        file_extension='.txt',
        value_type=ValueType.ABSORBANCE,
        weathering=WeatheringStatus.PRISTINE,
        has_header=False,
        delimiter=r'\s+',       # space / whitespace
        wavenumber_col=0,
        intensity_col=1,
        notes='Headerless, space-delimited, (wavenumber, absorbance).',
    ),

    # ----- SLOPP-E (weathered, folder of .txt, space-delimited) -------------
    'SLOPP-E': DatasetConfig(
        name='SLOPP-E',
        dir_name='SLOPP-E',
        structure_type=StructureType.FOLDER_PER_CLASS,
        file_extension='.txt',
        value_type=ValueType.ABSORBANCE,
        weathering=WeatheringStatus.WEATHERED,
        has_header=False,
        delimiter=r'\s+',
        wavenumber_col=0,
        intensity_col=1,
        notes='Same as SLOPP but environmentally weathered.',
    ),

    # ----- FLOPP (pristine, folder of .csv, %T) ----------------------------
    'FLOPP': DatasetConfig(
        name='FLOPP',
        dir_name='FLOPP',
        structure_type=StructureType.FOLDER_PER_CLASS,
        file_extension='.CSV',
        value_type=ValueType.TRANSMITTANCE,   # confirmed %T
        weathering=WeatheringStatus.PRISTINE,
        has_header=False,
        delimiter=',',
        wavenumber_col=0,
        intensity_col=1,
        notes='CSV, no header, (wavenumber, %transmittance).',
    ),

    # ----- FLOPP-E (weathered, folder of .csv, %T) -------------------------
    'FLOPP-E': DatasetConfig(
        name='FLOPP-E',
        dir_name='FLOPP-E',
        structure_type=StructureType.FOLDER_PER_CLASS,
        file_extension='.CSV',
        value_type=ValueType.TRANSMITTANCE,   # confirmed %T
        weathering=WeatheringStatus.WEATHERED,
        has_header=False,
        delimiter=',',
        wavenumber_col=0,
        intensity_col=1,
        notes='Same as FLOPP but environmentally weathered.',
    ),

    # ----- Data_Gov (mixed, folder of .0.dpt, comma-delimited) -------------
    'Data_Gov': DatasetConfig(
        name='Data_Gov',
        dir_name='Data_Gov',
        structure_type=StructureType.FOLDER_PER_CLASS,
        file_extension='.0.dpt',
        value_type=ValueType.ABSORBANCE,
        weathering=WeatheringStatus.MIXED,     # not specified → mixed
        has_header=False,
        delimiter=',',
        wavenumber_col=0,
        intensity_col=1,
        notes=(
            'Comma-delimited .0.dpt files. Subfolder names use bracket '
            'format like "[PE] Polyethylene". Weathering status unknown.'
        ),
    ),

    # ----- Zenodo C4 (pristine, wide CSV, %T, 4 cm distance) ---------------
    'Zenodo_C4': DatasetConfig(
        name='Zenodo_C4',
        dir_name='Zenodo',
        structure_type=StructureType.WIDE_CSV,
        file_extension='.csv',
        value_type=ValueType.TRANSMITTANCE,
        weathering=WeatheringStatus.PRISTINE,
        has_header=True,
        delimiter=',',
        metadata_cols=['IDE', 'Polymer', 'Technic', 'Sample', 'BR', 'RST'],
        notes=(
            'Wide CSV. Rows = samples. Columns: IDE, Polymer, Technic, '
            'Sample, BR, RST, then alternating Data(x), Data(y), ... '
            'Data(x) = wavenumber, Data(y) = %transmittance. '
            'C4 = 4 cm test distance.'
        ),
    ),

    # ----- Zenodo C8 (pristine, wide CSV, %T, 8 cm distance) ---------------
    'Zenodo_C8': DatasetConfig(
        name='Zenodo_C8',
        dir_name='Zenodo',
        structure_type=StructureType.WIDE_CSV,
        file_extension='.csv',
        value_type=ValueType.TRANSMITTANCE,
        weathering=WeatheringStatus.PRISTINE,
        has_header=True,
        delimiter=',',
        metadata_cols=['IDE', 'Polymer', 'Technic', 'Sample', 'BR', 'RST'],
        notes=(
            'Same format as Zenodo_C4 but C8 = 8 cm test distance.'
        ),
    ),

    # ----- OpenSpecy (mixed, RData long-format) -----------------------------
    'OpenSpecy': DatasetConfig(
        name='OpenSpecy',
        dir_name='OpenSpecy',
        structure_type=StructureType.RDATA_LONG,
        file_extension='.RData',
        value_type=ValueType.UNKNOWN,    # must infer
        weathering=WeatheringStatus.MIXED,
        has_header=True,
        rdata_library_file='ftir_library.RData',
        rdata_metadata_file='ftir_metadata.RData',
        rdata_join_key='SampleName',
        rdata_library_cols={
            'wavenumber': 'Wavelength',
            'intensity':  'Intensity',
            'sample_name': 'SampleName',
            'group':      'group',
        },
        rdata_metadata_label_col='SpectrumIdentity',
        rdata_group_col='group',
        notes=(
            'ftir_library.RData is LONG format with columns: '
            'Wavelength, Intensity, SampleName, group.  '
            'Each SampleName is a numeric sample ID. group is a '
            'numeric class code.  ftir_metadata.RData has one row '
            'per group with SpectrumIdentity = polymer name.  '
            'Join: library.group → metadata.group (or row index) '
            'to get polymer label, then pivot SampleName+Wavelength '
            'to get one spectrum per sample.'
        ),
    ),
}


# =============================================================================
# ACCESS FUNCTIONS
# =============================================================================

def get_dataset_config(name: str) -> DatasetConfig:
    """
    Get configuration for a specific dataset.

    Parameters
    ----------
    name : str
        Dataset name (e.g., 'SLOPP', 'Zenodo_C4', 'OpenSpecy').

    Returns
    -------
    DatasetConfig

    Raises
    ------
    KeyError
        If dataset name is not recognised.
    """
    if name not in _DATASET_CONFIGS:
        available = ', '.join(sorted(_DATASET_CONFIGS.keys()))
        raise KeyError(
            f"Unknown dataset: '{name}'. Available: {available}"
        )
    return _DATASET_CONFIGS[name]


def get_all_dataset_configs() -> Dict[str, DatasetConfig]:
    """Get configurations for all datasets."""
    return dict(_DATASET_CONFIGS)


def list_dataset_names() -> List[str]:
    """Return sorted list of all known dataset names."""
    return sorted(_DATASET_CONFIGS.keys())


def harmonize_label(raw_label: str, strict: bool = False) -> Optional[str]:
    """
    Map a raw label string to the canonical polymer name.

    Tries, in order:
        1. Direct lookup
        2. Case-insensitive lookup
        3. Bracket-prefix extraction:  ``[PE] Polyethylene`` → lookup ``PE``
        4. Substring matching

    Parameters
    ----------
    raw_label : str
        Raw label from dataset.
    strict : bool
        If True, return None for unmapped labels.
        If False, return the cleaned raw_label as-is.

    Returns
    -------
    str or None
        Canonical label, or None if strict and unmapped.
    """
    cleaned = raw_label.strip()

    # 1) Direct lookup
    if cleaned in LABEL_HARMONIZATION_MAP:
        return LABEL_HARMONIZATION_MAP[cleaned]

    # 2) Case-insensitive
    lower = cleaned.lower()
    for key, value in LABEL_HARMONIZATION_MAP.items():
        if key.lower() == lower:
            return value

    # 3) Bracket-prefix:  "[PE] Polyethylene" → try "PE" and full string
    bracket_match = re.match(r'\[([A-Za-z]+)\]\s*(.*)', cleaned)
    if bracket_match:
        abbrev = bracket_match.group(1).strip()
        full_name = bracket_match.group(2).strip()

        # Try abbreviation
        if abbrev in LABEL_HARMONIZATION_MAP:
            return LABEL_HARMONIZATION_MAP[abbrev]
        if abbrev.upper() in LABEL_HARMONIZATION_MAP:
            return LABEL_HARMONIZATION_MAP[abbrev.upper()]

        # Try full name after bracket
        if full_name in LABEL_HARMONIZATION_MAP:
            return LABEL_HARMONIZATION_MAP[full_name]
        for key, value in LABEL_HARMONIZATION_MAP.items():
            if key.lower() == full_name.lower():
                return value

    # 4) Substring matching (be conservative — require decent overlap)
    for key, value in LABEL_HARMONIZATION_MAP.items():
        if len(key) >= 3 and (key.lower() in lower or lower in key.lower()):
            return value

    if strict:
        return None

    return cleaned


def is_standard_class(label: str) -> bool:
    """Check whether a label belongs to the standard polymer classes."""
    return label in STANDARD_POLYMER_CLASSES


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing dataset_configs...")
    print("=" * 60)

    names = list_dataset_names()
    print(f"\nRegistered datasets ({len(names)}):")
    for name in names:
        cfg = get_dataset_config(name)
        print(
            f"  {name:15s} | {cfg.structure_type.value:20s} | "
            f"{cfg.file_extension:8s} | {cfg.weathering.value:10s} | "
            f"{cfg.value_type.value}"
        )

    # Test label harmonization — including all known edge cases
    test_labels = [
        # Standard
        'PE', 'PP', 'PS', 'PET', 'PVC',
        # Case variants
        'pe', 'Polyethylene', 'HDPE', 'LDPE',
        # SLOPP full names
        'Acrylic', 'Acrylonitrile Butadiene Styrene', 'Cellulose Acetate',
        'Cotton', 'Polyamide', 'Polycarbonate', 'Polyester',
        'Polyethylene Vinyl Acetate', 'Polymethyl Methacrylate',
        # SLOPP-E special
        'Dyed Cellulose', 'Polybutylene Terephthalate',
        'Polyethylene Terephthalate-co-Polycarbonate',
        'Polyethylene-co-Polypropylene',
        # FLOPP abbreviations
        'AC', 'CO', 'R', 'PEA', 'PEVA',
        # FLOPP-E abbreviations
        'CA', 'CE', 'SR', 'EAA', 'EVA',
        # Data_Gov bracket format
        '[PE] Polyethylene', '[PVC] Polyvinyl Chloride',
        '[PETE] Polyethylene Terephthalate', '[PP] Polypropylene',
        '[PS] Polystyrene', '[PU] Polyurethane',
        '[ABS] Acrylonitrile Butadiene Styrene',
        '[PC] Polycarbonate', '[PLA] Polylactic Acid',
        'Straws', 'Nylon',
        # Unknown
        'UnknownPolymer123',
    ]
    print("\nLabel harmonization:")
    for raw in test_labels:
        canonical = harmonize_label(raw)
        is_std = is_standard_class(canonical) if canonical else False
        print(f"  '{raw:50s}' -> '{canonical:12s}' (standard: {is_std})")

    # Strict mode
    result = harmonize_label('SomeRandomThing', strict=True)
    assert result is None, "Strict mode should return None for unknown"
    print(f"\n  Strict mode unknown: {result}")

    print(f"\nStandard classes ({len(STANDARD_POLYMER_CLASSES)}):")
    print(f"  {STANDARD_POLYMER_CLASSES}")

    print("\n✅ dataset_configs tests passed!")