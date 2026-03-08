#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data Loader for Microplastic FTIR Classification
==================================================

Loads raw spectral data from all supported dataset formats into a
standardised in-memory representation.  Each dataset is loaded
according to its ``DatasetConfig`` so the loader itself contains
**no dataset-specific if/elif branches** — all structural knowledge
lives in ``dataset_configs.py``.

Supported structures:
    - FOLDER_PER_CLASS:  one file per spectrum, subfolders = classes
      (SLOPP, SLOPP-E, FLOPP, FLOPP-E, Data_Gov)
    - WIDE_CSV:  one CSV with rows = samples, alternating Data(x)/Data(y)
      (Zenodo C4 / C8)
    - RDATA_LONG:  two .RData files in long format joined by SampleName
      (OpenSpecy)

Output:
    Dict[str, List[RawSpectrum]]
"""

import os
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union
from collections import defaultdict

import numpy as np
import pandas as pd

from microplastic_ftir.data.dataset_configs import (
    DatasetConfig,
    StructureType,
    ValueType,
    WeatheringStatus,
    get_dataset_config,
    get_all_dataset_configs,
)
from microplastic_ftir.utils.logging_utils import get_logger, LogTimer
from microplastic_ftir.utils.checkpoint import ensure_dir

logger = get_logger(__name__)

# Optional: pyreadr for .RData files
try:
    import pyreadr
    HAS_PYREADR = True
except ImportError:
    HAS_PYREADR = False


# =============================================================================
# DATA STRUCTURES
# =============================================================================

class RawSpectrum(NamedTuple):
    """
    In-memory representation of a single raw spectrum before harmonisation.

    Fields
    ------
    wavenumbers : np.ndarray   — 1-D array of wavenumber values (cm⁻¹)
    intensities : np.ndarray   — 1-D array of intensity values
    raw_label   : str          — original label before harmonisation
    source      : str          — dataset name (e.g. 'SLOPP')
    filename    : str          — original file / sample identifier
    weathering  : str          — pristine / weathered / mixed / unknown
    value_type  : str          — absorbance / transmittance / unknown
    """
    wavenumbers: np.ndarray
    intensities: np.ndarray
    raw_label: str
    source: str
    filename: str
    weathering: str
    value_type: str


# =============================================================================
# DATA LOADER
# =============================================================================

class DataLoader:
    """
    Multi-format FTIR spectral data loader.

    Parameters
    ----------
    config : Config
        Project configuration (provides base data paths).
    datasets : list of str, optional
        Subset of dataset names to load.  If None, loads all available.
    skip_missing : bool
        If True, silently skip datasets whose directory does not exist.
    """

    def __init__(
        self,
        config: 'Config',
        datasets: Optional[List[str]] = None,
        skip_missing: bool = True,
    ):
        self.config = config
        self.skip_missing = skip_missing
        self._load_stats: Dict[str, Dict[str, Any]] = {}

        all_configs = get_all_dataset_configs()
        if datasets is not None:
            self.dataset_configs = {
                name: all_configs[name] for name in datasets
                if name in all_configs
            }
            unknown = set(datasets) - set(all_configs.keys())
            if unknown:
                logger.warning("Unknown dataset names ignored: %s", unknown)
        else:
            self.dataset_configs = all_configs

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def load_all_datasets(self) -> Dict[str, List[RawSpectrum]]:
        """
        Load all configured datasets.

        Returns
        -------
        dict   {dataset_name: list of RawSpectrum}
        """
        all_data: Dict[str, List[RawSpectrum]] = {}

        with LogTimer(logger, "Total data loading"):
            for name in self.dataset_configs:
                spectra = self.load_dataset(name)
                if spectra is not None and len(spectra) > 0:
                    all_data[name] = spectra

        total = sum(len(v) for v in all_data.values())
        logger.info(
            "Loaded %d datasets, %d total spectra", len(all_data), total,
        )
        for name, spectra in all_data.items():
            labels = set(s.raw_label for s in spectra)
            logger.info(
                "  %-15s: %5d spectra, %2d raw classes",
                name, len(spectra), len(labels),
            )

        return all_data

    def load_dataset(self, name: str) -> Optional[List[RawSpectrum]]:
        """Load a single dataset by name."""
        ds_config = self.dataset_configs.get(name)
        if ds_config is None:
            ds_config = get_dataset_config(name)

        data_dir = Path(self.config.paths.data_base) / ds_config.dir_name
        if not data_dir.exists():
            if self.skip_missing:
                logger.warning(
                    "Dataset dir not found, skipping: %s (%s)", name, data_dir,
                )
                return None
            raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

        with LogTimer(logger, f"Loading {name}"):
            if ds_config.structure_type == StructureType.FOLDER_PER_CLASS:
                spectra = self._load_folder_per_class(data_dir, ds_config)
            elif ds_config.structure_type == StructureType.WIDE_CSV:
                spectra = self._load_wide_csv(data_dir, ds_config)
            elif ds_config.structure_type == StructureType.RDATA_LONG:
                spectra = self._load_rdata_long(data_dir, ds_config)
            else:
                logger.error("Unsupported structure: %s", ds_config.structure_type)
                return None

        self._load_stats[name] = {
            'n_spectra': len(spectra),
            'n_classes': len(set(s.raw_label for s in spectra)),
            'weathering': ds_config.weathering.value,
        }
        logger.info("Loaded %-15s: %d spectra", name, len(spectra))
        return spectra

    def get_load_stats(self) -> Dict[str, Dict[str, Any]]:
        return dict(self._load_stats)

    # =========================================================================
    # FOLDER-PER-CLASS LOADER  (SLOPP, SLOPP-E, FLOPP, FLOPP-E, Data_Gov)
    # =========================================================================

    def _load_folder_per_class(
        self, data_dir: Path, ds_config: DatasetConfig,
    ) -> List[RawSpectrum]:
        """
        Layout::
            data_dir/
              ClassName/
                sample1.ext
                sample2.ext
        """
        spectra: List[RawSpectrum] = []
        ext = ds_config.file_extension

        subdirs = sorted([
            d for d in data_dir.iterdir()
            if d.is_dir() and not d.name.startswith('.')
        ])

        if not subdirs:
            logger.warning(
                "%s: no subfolders in %s, trying root-level files",
                ds_config.name, data_dir,
            )
            subdirs = [data_dir]

        for subdir in subdirs:
            raw_label = 'Unknown' if subdir == data_dir else subdir.name

            # Glob for matching files
            if ext == '.0.dpt':
                files = sorted(set(
                    list(subdir.glob('*.0.dpt')) +
                    list(subdir.glob('*.dpt'))
                ))
            else:
                files = sorted(subdir.glob(f'*{ext}'))

            if not files:
                logger.debug("%s: no %s files in %s", ds_config.name, ext, subdir)
                continue

            for filepath in files:
                try:
                    spectrum = self._read_spectrum_file(filepath, ds_config, raw_label)
                    if spectrum is not None:
                        spectra.append(spectrum)
                except Exception as e:
                    logger.warning("Failed to read %s: %s", filepath.name, e)

        return spectra

    def _read_spectrum_file(
        self, filepath: Path, ds_config: DatasetConfig, raw_label: str,
    ) -> Optional[RawSpectrum]:
        """Read a single 2-column spectrum file (txt / csv / dpt)."""
        sep = ds_config.delimiter

        try:
            df = pd.read_csv(
                filepath,
                sep=sep,
                header=0 if ds_config.has_header else None,
                skiprows=ds_config.skip_rows,
                encoding=ds_config.encoding,
                engine='python',
                on_bad_lines='skip',
            )
        except Exception as e:
            logger.debug("pd.read_csv failed for %s: %s", filepath.name, e)
            try:
                data = np.loadtxt(filepath, encoding=ds_config.encoding)
                df = pd.DataFrame(data)
            except Exception as e2:
                logger.warning(
                    "Cannot parse %s: %s / %s", filepath.name, e, e2,
                )
                return None

        if df.shape[0] < 10 or df.shape[1] < 2:
            logger.debug(
                "Skipping %s: shape %s too small", filepath.name, df.shape,
            )
            return None

        wn_col = ds_config.wavenumber_col
        int_col = ds_config.intensity_col

        if isinstance(wn_col, int) and isinstance(int_col, int):
            wavenumbers = pd.to_numeric(df.iloc[:, wn_col], errors='coerce').values
            intensities = pd.to_numeric(df.iloc[:, int_col], errors='coerce').values
        else:
            wavenumbers = pd.to_numeric(df[wn_col], errors='coerce').values
            intensities = pd.to_numeric(df[int_col], errors='coerce').values

        valid = np.isfinite(wavenumbers) & np.isfinite(intensities)
        if valid.sum() < 10:
            logger.debug("Skipping %s: too few valid points", filepath.name)
            return None

        wavenumbers = wavenumbers[valid]
        intensities = intensities[valid]

        # Ascending wavenumber order
        if len(wavenumbers) > 1 and wavenumbers[0] > wavenumbers[-1]:
            wavenumbers = wavenumbers[::-1]
            intensities = intensities[::-1]

        # Value type
        value_type = ds_config.value_type.value
        if ds_config.value_type == ValueType.UNKNOWN:
            value_type = self._infer_value_type(intensities)

        return RawSpectrum(
            wavenumbers=wavenumbers,
            intensities=intensities,
            raw_label=raw_label,
            source=ds_config.name,
            filename=filepath.name,
            weathering=ds_config.weathering.value,
            value_type=value_type,
        )

    # =========================================================================
    # WIDE-CSV LOADER  (Zenodo C4 / C8)
    # =========================================================================

    def _load_wide_csv(
        self, data_dir: Path, ds_config: DatasetConfig,
    ) -> List[RawSpectrum]:
        """
        Wide-format CSV where each row is one sample::

            IDE, Polymer, Technic, Sample, BR, RST,
            Data(x), Data(y), Data(x), Data(y), ...

        Data(x) = wavenumber,  Data(y) = %transmittance.
        The wavenumber grid is the *same for every row* — stored
        redundantly in the Data(x) columns.
        """
        spectra: List[RawSpectrum] = []

        csv_files = sorted(data_dir.glob(f'*{ds_config.file_extension}'))
        if not csv_files:
            logger.warning("%s: no CSV files in %s", ds_config.name, data_dir)
            return spectra

        for csv_file in csv_files:
            # Filter: if both C4 and C8 live in the same folder, pick the
            # right file for this config
            fname_lower = csv_file.name.lower()
            if ds_config.name == 'Zenodo_C4' and 'c8' in fname_lower:
                continue
            if ds_config.name == 'Zenodo_C8' and 'c4' in fname_lower:
                continue
            # Also skip if the other name is explicitly in the filename
            # but allow generic filenames through
            if ds_config.name == 'Zenodo_C4' and 'c8' in fname_lower and 'c4' not in fname_lower:
                continue
            if ds_config.name == 'Zenodo_C8' and 'c4' in fname_lower and 'c8' not in fname_lower:
                continue

            logger.debug("Reading wide CSV: %s", csv_file.name)

            try:
                df = pd.read_csv(
                    csv_file,
                    encoding=ds_config.encoding,
                    low_memory=False,
                )
            except Exception as e:
                logger.warning("Failed to read %s: %s", csv_file.name, e)
                continue

            if df.empty:
                continue

            # --- Identify metadata and data columns --------------------------
            meta_col_names = [c.strip() for c in ds_config.metadata_cols]
            all_cols = list(df.columns)

            # Locate first Data(x) column position
            first_data_idx = None
            for i, col in enumerate(all_cols):
                if str(col).strip().startswith('Data('):
                    first_data_idx = i
                    break

            if first_data_idx is None:
                # Fallback: everything after known metadata columns
                present_meta = [c for c in meta_col_names if c in all_cols]
                if present_meta:
                    first_data_idx = max(all_cols.index(c) for c in present_meta) + 1
                else:
                    first_data_idx = 0

            data_cols = all_cols[first_data_idx:]
            # Alternating: even indices = Data(x), odd = Data(y)
            data_x_indices = list(range(0, len(data_cols), 2))
            data_y_indices = list(range(1, len(data_cols), 2))
            data_x_cols = [data_cols[i] for i in data_x_indices]
            data_y_cols = [data_cols[i] for i in data_y_indices]

            if not data_y_cols:
                logger.warning(
                    "%s: no intensity columns found in %s",
                    ds_config.name, csv_file.name,
                )
                continue

            # --- Extract wavenumber grid from first valid row -----------------
            # All rows share the same wavenumber grid; extract once.
            first_valid = df.iloc[0]
            try:
                wavenumbers = pd.to_numeric(
                    first_valid[data_x_cols], errors='coerce'
                ).values.astype(np.float64)
            except Exception:
                logger.warning(
                    "%s: cannot parse wavenumber grid from %s",
                    ds_config.name, csv_file.name,
                )
                continue

            # Verify: wavenumbers should look like FTIR range
            wn_valid = wavenumbers[np.isfinite(wavenumbers)]
            if len(wn_valid) < 10:
                logger.warning("%s: wavenumber grid has too few valid values", ds_config.name)
                continue

            # --- Identify label column ----------------------------------------
            label_col = None
            for candidate in ['Polymer', 'polymer']:
                if candidate in df.columns:
                    label_col = candidate
                    break

            sample_col = None
            for candidate in ['Sample', 'sample', 'IDE', 'ide']:
                if candidate in df.columns:
                    sample_col = candidate
                    break

            # --- Process each row (sample) ------------------------------------
            for idx, row in df.iterrows():
                try:
                    intensities = pd.to_numeric(
                        row[data_y_cols], errors='coerce'
                    ).values.astype(np.float64)

                    raw_label = str(row[label_col]).strip() if label_col else 'Unknown'
                    sample_id = str(row[sample_col]).strip() if sample_col else f"row_{idx}"

                    valid = np.isfinite(wavenumbers) & np.isfinite(intensities)
                    if valid.sum() < 10:
                        continue

                    wn_clean = wavenumbers[valid].copy()
                    int_clean = intensities[valid].copy()

                    if len(wn_clean) > 1 and wn_clean[0] > wn_clean[-1]:
                        wn_clean = wn_clean[::-1]
                        int_clean = int_clean[::-1]

                    spectra.append(RawSpectrum(
                        wavenumbers=wn_clean,
                        intensities=int_clean,
                        raw_label=raw_label,
                        source=ds_config.name,
                        filename=f"{csv_file.stem}_{sample_id}",
                        weathering=ds_config.weathering.value,
                        value_type=ds_config.value_type.value,
                    ))
                except Exception as e:
                    logger.debug("Row %d in %s failed: %s", idx, csv_file.name, e)

        return spectra

    # =========================================================================
    # RDATA LONG-FORMAT LOADER  (OpenSpecy)
    # =========================================================================

    def _load_rdata_long(
        self, data_dir: Path, ds_config: DatasetConfig,
    ) -> List[RawSpectrum]:
        """
        Load spectra from OpenSpecy .RData files (long format).

        ftir_library.RData columns:
            Wavelength, Intensity, SampleName, group

            - Each row is ONE (wavenumber, intensity) measurement.
            - SampleName = numeric sample ID (1, 2, 3, ...).
            - group = numeric class code.

        ftir_metadata.RData columns:
            SpectrumIdentity, ..., SampleName, ...

            - Each row describes one sample/group.
            - SpectrumIdentity = polymer name (e.g. 'HDPE').

        Steps:
            1. Load both files.
            2. Map group → SpectrumIdentity using metadata.
            3. Merge group-level label onto library rows.
            4. Pivot: for each unique SampleName, collect
               (Wavelength, Intensity) pairs into arrays.
        """
        if not HAS_PYREADR:
            logger.error(
                "pyreadr is required for OpenSpecy. "
                "Install with: pip install pyreadr"
            )
            return []

        spectra: List[RawSpectrum] = []

        lib_path = data_dir / ds_config.rdata_library_file
        meta_path = data_dir / ds_config.rdata_metadata_file

        if not lib_path.exists():
            logger.warning("OpenSpecy library not found: %s", lib_path)
            return spectra
        if not meta_path.exists():
            logger.warning("OpenSpecy metadata not found: %s", meta_path)
            return spectra

        # --- Load library ---------------------------------------------------
        logger.debug("Loading OpenSpecy library: %s", lib_path)
        try:
            lib_data = pyreadr.read_r(str(lib_path))
            lib_df = list(lib_data.values())[0]
        except Exception as e:
            logger.error("Failed to read library RData: %s", e)
            return spectra

        logger.debug("Library shape: %s, columns: %s", lib_df.shape, list(lib_df.columns))

        # --- Load metadata ---------------------------------------------------
        logger.debug("Loading OpenSpecy metadata: %s", meta_path)
        try:
            meta_data = pyreadr.read_r(str(meta_path))
            meta_df = list(meta_data.values())[0]
        except Exception as e:
            logger.error("Failed to read metadata RData: %s", e)
            return spectra

        logger.debug("Metadata shape: %s, columns: %s", meta_df.shape, list(meta_df.columns))

        # --- Resolve column names from config --------------------------------
        col_map = ds_config.rdata_library_cols
        wn_col = col_map.get('wavenumber', 'Wavelength')
        int_col = col_map.get('intensity', 'Intensity')
        sn_col = col_map.get('sample_name', 'SampleName')
        grp_col = col_map.get('group', 'group')
        label_col = ds_config.rdata_metadata_label_col or 'SpectrumIdentity'

        # Validate columns exist
        for col, df_name, df_ref in [
            (wn_col, 'library', lib_df),
            (int_col, 'library', lib_df),
            (sn_col, 'library', lib_df),
        ]:
            if col not in df_ref.columns:
                logger.error(
                    "Column '%s' not found in %s. Available: %s",
                    col, df_name, list(df_ref.columns),
                )
                return spectra

        # --- Build group → polymer label mapping -----------------------------
        # Try to use group column in both library and metadata
        group_to_label: Dict[Any, str] = {}

        if grp_col in lib_df.columns and label_col in meta_df.columns:
            # The metadata may have one row per group, or SampleName may
            # map directly.  Try both strategies.

            if grp_col in meta_df.columns:
                # Direct: metadata has a 'group' column
                for _, row in meta_df.iterrows():
                    g = row[grp_col]
                    label = str(row[label_col]).strip()
                    if pd.notna(g) and label:
                        group_to_label[g] = label
            elif sn_col in meta_df.columns:
                # Metadata rows index by SampleName; map each SampleName
                # to its group from the library, then to the label
                # But that's circular — instead, match row-by-row
                for _, row in meta_df.iterrows():
                    sn = row.get(sn_col, row.name)
                    label = str(row[label_col]).strip()
                    if pd.notna(sn) and label:
                        group_to_label[sn] = label

            logger.debug("Built group→label map with %d entries", len(group_to_label))

            if not group_to_label:
                # Fallback: use metadata index as group
                for idx, row in meta_df.iterrows():
                    label = str(row[label_col]).strip()
                    if label:
                        group_to_label[idx] = label
                        # Also try 1-indexed
                        group_to_label[idx + 1] = label
                logger.debug(
                    "Fallback: built group→label map from index (%d entries)",
                    len(group_to_label),
                )

        elif label_col in meta_df.columns:
            # No group column in library — try SampleName-based join
            if sn_col in meta_df.columns:
                for _, row in meta_df.iterrows():
                    sn = row[sn_col]
                    label = str(row[label_col]).strip()
                    if pd.notna(sn) and label:
                        group_to_label[sn] = label
            logger.debug("SampleName→label map: %d entries", len(group_to_label))
        else:
            logger.error(
                "Cannot find label column '%s' in metadata. Columns: %s",
                label_col, list(meta_df.columns),
            )
            return spectra

        # --- Attach labels to library rows -----------------------------------
        if grp_col in lib_df.columns:
            lib_df['_polymer_label'] = lib_df[grp_col].map(group_to_label)
        else:
            lib_df['_polymer_label'] = lib_df[sn_col].map(group_to_label)

        # Drop rows with no label
        n_before = len(lib_df)
        lib_df = lib_df.dropna(subset=['_polymer_label'])
        n_dropped = n_before - len(lib_df)
        if n_dropped > 0:
            logger.info("Dropped %d library rows with no label mapping", n_dropped)

        if lib_df.empty:
            logger.warning("No labelled spectra after mapping")
            return spectra

        # --- Pivot: group by SampleName to build one spectrum per sample ------
        logger.debug("Pivoting by SampleName...")

        # Ensure numeric types
        lib_df[wn_col] = pd.to_numeric(lib_df[wn_col], errors='coerce')
        lib_df[int_col] = pd.to_numeric(lib_df[int_col], errors='coerce')

        grouped = lib_df.groupby(sn_col)
        n_groups = grouped.ngroups
        logger.debug("Found %d unique samples in library", n_groups)

        for sample_name, group_df in grouped:
            try:
                # Sort by wavenumber
                group_df = group_df.sort_values(wn_col)

                wavenumbers = group_df[wn_col].values.astype(np.float64)
                intensities = group_df[int_col].values.astype(np.float64)

                # Get label (should be same for all rows in group)
                raw_label = group_df['_polymer_label'].iloc[0]
                if not isinstance(raw_label, str):
                    raw_label = str(raw_label)

                # Remove non-finite
                valid = np.isfinite(wavenumbers) & np.isfinite(intensities)
                if valid.sum() < 10:
                    continue

                wavenumbers = wavenumbers[valid]
                intensities = intensities[valid]

                # Ascending order
                if len(wavenumbers) > 1 and wavenumbers[0] > wavenumbers[-1]:
                    wavenumbers = wavenumbers[::-1]
                    intensities = intensities[::-1]

                # Infer value type
                value_type = self._infer_value_type(intensities)

                spectra.append(RawSpectrum(
                    wavenumbers=wavenumbers,
                    intensities=intensities,
                    raw_label=raw_label,
                    source=ds_config.name,
                    filename=f"sample_{sample_name}",
                    weathering=ds_config.weathering.value,
                    value_type=value_type,
                ))
            except Exception as e:
                logger.debug("OpenSpecy sample %s failed: %s", sample_name, e)

        logger.info("OpenSpecy: extracted %d spectra from %d samples", len(spectra), n_groups)
        return spectra

    # =========================================================================
    # UTILITY
    # =========================================================================

    @staticmethod
    def _infer_value_type(intensities: np.ndarray) -> str:
        """
        Heuristic to detect absorbance vs transmittance.

        - %T:  most values in [0, 105], median > 10
        - Fractional T:  most values in [0, 1.1], 0.1 < median < 1.0
        - Otherwise → absorbance
        """
        valid = intensities[np.isfinite(intensities)]
        if len(valid) == 0:
            return ValueType.UNKNOWN.value

        med = np.median(valid)
        p05 = np.percentile(valid, 5)
        p95 = np.percentile(valid, 95)

        if p05 >= -5 and p95 <= 105 and med > 10:
            return ValueType.TRANSMITTANCE.value
        if p05 >= -0.1 and p95 <= 1.1 and 0.1 < med < 1.0:
            return ValueType.TRANSMITTANCE.value

        return ValueType.ABSORBANCE.value

    def validate_spectrum(
        self,
        spectrum: RawSpectrum,
        min_points: int = 50,
        wn_range: Tuple[float, float] = (300, 5000),
    ) -> bool:
        """Basic quality validation."""
        wn = spectrum.wavenumbers
        ints = spectrum.intensities

        if len(wn) < min_points:
            return False
        if wn.min() > wn_range[0] + 200 or wn.max() < wn_range[1] - 1000:
            return False
        if np.std(ints) < 1e-10:
            return False
        if not np.any(np.isfinite(ints)):
            return False
        return True


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == '__main__':
    print("Testing DataLoader (dry run)...")
    print("=" * 60)

    from microplastic_ftir.config import Config
    config = Config()
    loader = DataLoader(config, skip_missing=True)

    print("\nConfigured datasets:")
    for name, ds_cfg in loader.dataset_configs.items():
        data_dir = Path(config.paths.data_base) / ds_cfg.dir_name
        exists = data_dir.exists()
        print(
            f"  {name:15s} | {ds_cfg.structure_type.value:20s} | "
            f"delim={repr(ds_cfg.delimiter):8s} | "
            f"type={ds_cfg.value_type.value:15s} | "
            f"exists={exists}"
        )

    print("\nAttempting to load all datasets...")
    raw_data = loader.load_all_datasets()

    if raw_data:
        print(f"\nLoaded {sum(len(v) for v in raw_data.values())} spectra:")
        for name, spectra in raw_data.items():
            print(f"  {name}: {len(spectra)} spectra")
            if spectra:
                s = spectra[0]
                print(
                    f"    First: wn=[{s.wavenumbers[0]:.1f}..{s.wavenumbers[-1]:.1f}], "
                    f"pts={len(s.wavenumbers)}, label='{s.raw_label}', "
                    f"type={s.value_type}"
                )
    else:
        print("\nNo datasets found (expected if data dirs not configured)")

    print("\n✅ DataLoader test complete!")