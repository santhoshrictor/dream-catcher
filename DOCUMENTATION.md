# Astral Nova NeuroHack — Development Documentation & Change Log

This document records every action, file creation, change, modification, and verification step performed on `astral-nova-neurohack`, with explicit local timestamps (`+05:30`).

---

## Project Metadata
- **Project:** `astral-nova-neurohack`
- **Team:** Team Astral Nova (NeuroHack / Shaastra 2027)
- **Task:** Software-only EEG emotion & stress detection (region-wise / lobe-by-lobe build)
- **Active Stage:** Stage 1 — Frontal Lobe
- **Workspace:** `c:\Users\sandy\Desktop\Dream Catcher\astral-nova-neurohack`

---

## Chronological Log

### 2026-12-31 14:47:14 +05:30 — Environment Inspection
- Checked workspace directory (`c:\Users\sandy\Desktop\Dream Catcher`): empty.
- Checked Python version: `Python 3.14.6` (`C:\Python314\python.exe`).
- Audited installed packages: `numpy 2.5.2`, `pandas 3.0.5`, `scipy 1.18.1`, `matplotlib 3.11.1`, `PyYAML 6.0.3`, `pyarrow 25.0.1`, `streamlit 1.62.0` present.
- Identified missing packages required by repo/tests: `scikit-learn`, `joblib`, `mne`, `pytest`.

### 2026-12-31 14:48:00 +05:30 — Stage 1 Scaffold Created
- Created `SPEC.md` defining Stage 1 scope, hard constraints, architecture, data bundle contract, and DSP defaults.
- Created `requirements.txt` with standard software-only dependencies (no hardware drivers, no deep learning pretrained weights).
- Created configuration files:
  - `configs/01_frontal.yaml` (active Stage 1 config)
  - `configs/02_frontal_temporal.yaml` (planned Stage 2 config)
  - `configs/03_all_regions.yaml` (planned full-region config)
- Created `DOCUMENTATION.md` (this file) to maintain timestamped records of all work.

### 2026-12-31 14:48:45 +05:30 — Core Modules Implemented (`src/core/*`)
- Created `src/__init__.py` and `src/core/__init__.py`.
- Created `src/core/io_adapters.py`:
  - `DataBundle` normalized dataclass (`mode` in `{"epochs", "tabular"}`).
  - `inspect_file(path)` supporting CSV/Parquet, NPZ, MAT/H5 (optional `h5py`), and EDF/BDF/FIF/SET/VHDR via `mne`.
  - `load_bundle(path, ...)` normalizing inputs into `DataBundle`.
  - Reproducible synthetic fixture generators (`make_synthetic_epochs_bundle`, `make_synthetic_tabular_bundle`).
- Created `src/core/dsp.py`:
  - `clean_epochs(epochs, fs, l_freq=1.0, h_freq=45.0, notch_freq=50.0)` with Butterworth bandpass, 50 Hz IIR notch (India), zero-phase `filtfilt`, and Nyquist guards.
  - `bandpower_and_de(epoch, fs)` computing Welch PSD bandpower (Delta, Theta, Alpha, Beta, Gamma) + Differential Entropy (`0.5 * log(2 * pi * e * var)` / log-bandpower proxy) using `np.trapezoid`.
- Created `src/core/cv_runner.py`:
  - Leakage-free `sklearn.pipeline.Pipeline` (`SimpleImputer("median")` → `StandardScaler` → optional `SelectKBest(mutual_info_classif)` → classifier).
  - Classifiers: `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier` (trained strictly from scratch).
  - Grouped CV policy: `LeaveOneGroupOut` when `n_groups <= 6`, else `GroupKFold(n_splits=min(5, n_groups))`, explicit `NON-GROUPED` flag if falling back to `StratifiedKFold`.
  - CLI entrypoint: `python -m src.core.cv_runner --config configs/01_frontal.yaml`.

### 2026-12-31 14:49:10 +05:30 — Region Plugins & Stubs Created (`src/regions/*`, `src/fusion.py`)
- Created `src/regions/base.py`: `RegionPlugin` ABC, `RegionOutput`, `normalize_channel_label`, case-insensitive `match_10_20_channels`, and boundary-safe `match_tabular_columns`.
- Created `src/regions/frontal.py` (**Stage 1 FULL**): maps `FP1`, `FP2`, `AF7`, `AF8`, `F3`, `F4`, `FZ`, `F7`, `F8`, extracts per-channel bandpower + DE, computes homologous asymmetry differences (`F4-F3`, `AF8-AF7`, `FP2-FP1`, `F8-F7`), and supports tabular bandpower DataFrames.
- Created Stage 2–5 safe-skip stubs: `temporal.py`, `parietal.py`, `occipital.py`, `central.py`.
- Created `src/regions/__init__.py` registry and `src/fusion.py` stub (`NotImplementedError` until after Stage 1 verification).

### 2026-12-31 14:49:35 +05:30 — Tests & Ablation Report Created
- Created `tests/test_pipeline.py` covering DSP + Nyquist guard, `(48, 8, 300)` synthetic epoch pipeline, tabular bandpower DataFrame, Muse-like partial-channel fallback (`TP9`, `AF7`, `AF8`, `TP10`), missing-frontal safe skip, stub safe skips, no-leakage pipeline step check, CV fallback flags, CSV/NPZ inspection & loading, and `run_from_config`.
- Created `reports/region_ablation.md` Stage 1–5 ablation template.

### 2026-12-31 14:50:11 +05:30 — Dependencies Installed
- Installed missing packages via `python -m pip install scikit-learn joblib mne pytest`:
  - `scikit-learn 1.10.0`, `joblib 1.6.0`, `mne 1.13.2`, `pytest 9.2.0` (plus transitive deps).

### 2026-12-31 14:50:40 +05:30 — Initial Verification Run & Bug Fix
- Ran `python -m pytest -q`: `7 passed, 73 warnings in 15.40s`.
- **Issue detected:** 72 scikit-learn `UserWarning: A single label was found in 'y_true' and 'y_pred'` warnings caused by `y = i % n_classes` aligning with `groups = i % n_subjects` (even subjects got only class 0, odd subjects got only class 1).
- **Modification applied (`src/core/io_adapters.py`):** Changed synthetic label assignment to `y = (i // n_subjects) % n_classes` in both `make_synthetic_epochs_bundle` and `make_synthetic_tabular_bundle` so every held-out subject contains balanced classes.

### 2026-12-31 14:51:06 +05:30 — Clean Re-Verification Passed (Stage 1 Complete)
- Re-ran `python -m pytest -q`: `7 passed, 1 warning in 8.23s` (zero scikit-learn warnings; remaining warning is upstream `anyio` `CallSpec2` deprecation in Python site-packages).
- Re-ran `python -m src.core.cv_runner --config configs/01_frontal.yaml`:
  - `CV Strategy: LeaveOneGroupOut (n_groups=6) (grouped=True)`
  - `Samples: 48 | Features: 96`
  - `Region [frontal] -> ACTIVE | matched=['AF7', 'AF8', 'F3', 'F4', 'FP1', 'FP2'] | pairs=['F4-F3', 'AF8-AF7', 'FP2-FP1']`
  - `logreg`: `bal_acc=1.0000 | macro_f1=1.0000 | subj_bal_acc=1.0000 +/- 0.0000 | subj_f1=1.0000 +/- 0.0000`
  - `random_forest`: `bal_acc=1.0000 | macro_f1=1.0000 | subj_bal_acc=1.0000 +/- 0.0000 | subj_f1=1.0000 +/- 0.0000`
  - `hist_gbdt`: `bal_acc=1.0000 | macro_f1=1.0000 | subj_bal_acc=1.0000 +/- 0.0000 | subj_f1=1.0000 +/- 0.0000`
- Updated `reports/region_ablation.md` with verified Stage 1 synthetic baseline metrics.
- **Stopped after Stage 1** as requested; awaiting user verification before implementing Stages 2–5 or `fusion.py`.

---

### 2026-12-31 14:57:04 +05:30 — Stage 2 Implementation Started (Temporal / Temporo-Parietal)
- Implemented `src/regions/temporal.py` (`TemporalRegionPlugin`, `stage=2`, `implemented=True`):
  - Target channels: `T3`, `T4`, `T5`, `T6`, `T7`, `T8`, `TP7`, `TP8`, `TP9`, `TP10` (case-insensitive via `match_10_20_channels`).
  - Homologous asymmetry pairs (right − left): `TP10-TP9`, `TP8-TP7`, `T8-T7`, `T4-T3`, `T6-T5`.
  - Extracts per-channel Welch PSD bandpower + DE (Delta, Theta, Alpha, Beta, Gamma) plus broadband DE and asymmetry differences in both `epochs` and `tabular` modes.
  - Safely skips when no temporal/temporo-parietal channels exist.
- Updated `configs/02_frontal_temporal.yaml`:
  - Enabled `frontal` and `temporal` regions.
  - Aligned DSP (`1–45 Hz`, `50 Hz` notch, explicit `bands`) and CV (`select_k_best: 12`, `loso_threshold: 6`, `max_group_splits: 5`, `logreg`/`random_forest`/`hist_gbdt`) identically with `configs/01_frontal.yaml` for apples-to-apples ablation.
  - Removed premature `fusion:` block since `fusion.py` remains a stub.
- Kept `src/core/io_adapters.py`, `src/core/dsp.py`, `src/core/cv_runner.py`, `configs/01_frontal.yaml`, `parietal.py`, `occipital.py`, `central.py`, and `fusion.py` unchanged.

### 2026-12-31 14:57:30 +05:30 — Stage 2 Unit Tests Added (`tests/test_pipeline.py`)
- Updated stub assertion to check only Stages 3–5 (`ParietalRegionPlugin`, `OccipitalRegionPlugin`, `CentralRegionPlugin`).
- Added `test_temporal_epochs_muse_and_full_pairs`, `test_temporal_tabular_bandpower_dataframe`, `test_missing_temporal_channels_keeps_stage1_healthy`, and `test_run_from_config_stage2`.

### 2026-12-31 14:58:08 +05:30 — Stage 2 Verification Passed (Stopped After Stage 2)
- Ran `python -m pytest -q`: `11 passed, 1 warning in 19.11s` (only warning is upstream `anyio` `CallSpec2` deprecation notice).
- Ran `python -m src.core.cv_runner --config configs/01_frontal.yaml`:
  - `96` features (`AF7, AF8, F3, F4, FP1, FP2` + `F4-F3, AF8-AF7, FP2-FP1`)
  - `logreg`, `random_forest`, `hist_gbdt`: `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
- Ran `python -m src.core.cv_runner --config configs/02_frontal_temporal.yaml`:
  - `128` features (`96` frontal + `32` temporal from `TP9, TP10` + `TP10-TP9`)
  - `logreg`, `random_forest`, `hist_gbdt`: `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
- Updated `reports/region_ablation.md` with Stage 2 results alongside Stage 1.
- Note: On the synthetic fixture, both stages saturate at `1.0000`; real-dataset evaluation is required to measure whether Temporal improves generalization over Frontal-only.
- **Stopped after Stage 2** as requested; Stages 3–5 and `fusion.py` remain unimplemented stubs.

---

### 2026-12-31 14:59:06 +05:30 — Stage 3 Implementation Started (Parietal Lobe)
- Implemented `src/regions/parietal.py` (`ParietalRegionPlugin`, `stage=3`, `implemented=True`):
  - Target channels: `P3`, `P4`, `PZ`, `P1`, `P2`, `P7`, `P8`, `CP3`, `CP4`, `CPZ` (case-insensitive).
  - Homologous asymmetry pairs (right − left): `P4-P3`, `P2-P1`, `P8-P7`, `CP4-CP3`.
  - Extracts per-channel Welch PSD bandpower + DE (Delta, Theta, Alpha, Beta, Gamma), broadband DE, and asymmetry differences in both `epochs` and `tabular` modes, skipping cleanly when parietal channels are absent.
- Created `configs/03_frontal_temporal_parietal.yaml` enabling `frontal`, `temporal`, and `parietal` with identical DSP (`1–45 Hz`, `50 Hz` notch, explicit bands), CV (`select_k_best: 12`, `LeaveOneGroupOut` / `GroupKFold`), and model settings as Stages 1–2 (preserving `configs/03_all_regions.yaml` for Stage 5).
- Preserved `src/core/*`, `frontal.py`, `temporal.py`, `01_frontal.yaml`, `02_frontal_temporal.yaml`, and kept `occipital.py`, `central.py`, and `fusion.py` as stubs.

### 2026-12-31 14:59:35 +05:30 — Stage 3 Unit Tests Added (`tests/test_pipeline.py`)
- Updated stub-skip assertion to check only Stages 4–5 (`OccipitalRegionPlugin`, `CentralRegionPlugin`).
- Added `test_parietal_epochs_and_asymmetry_pairs`, `test_parietal_tabular_bandpower_dataframe`, `test_missing_parietal_channels_keeps_stages1_2_healthy`, and `test_run_from_config_stage3`.

### 2026-12-31 15:00:16 +05:30 — Stage 3 Verification Passed (Stopped After Stage 3)
- Ran `python -m pytest -q`: `15 passed, 1 warning in 21.06s` (only warning is upstream `anyio` `CallSpec2` deprecation notice).
- Ran `python -m src.core.cv_runner --config` on all three stages:
  - `01_frontal`: `96` features (`AF7, AF8, F3, F4, FP1, FP2` + `F4-F3, AF8-AF7, FP2-FP1`) → all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
  - `02_frontal_temporal`: `128` features (`+32` from `TP9, TP10` + `TP10-TP9`) → all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
  - `03_frontal_temporal_parietal`: `171` features (`+43` from `P3, P4, PZ` + `P4-P3`) → all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
- Updated `reports/region_ablation.md` with Stage 3 rows alongside Stages 1–2.
- **Stopped after Stage 3** as requested; `occipital.py`, `central.py`, and `fusion.py` remain unimplemented stubs.

---

### 2026-12-31 15:00:57 +05:30 — Stage 4 Implementation Started (Occipital Lobe)
- Implemented `src/regions/occipital.py` (`OccipitalRegionPlugin`, `stage=4`, `implemented=True`):
  - Target channels: `O1`, `O2`, `OZ`, `PO3`, `PO4`, `POZ`, `PO7`, `PO8` (case-insensitive).
  - Homologous asymmetry pairs (right − left): `O2-O1`, `PO4-PO3`, `PO8-PO7`.
  - Extracts per-channel Welch PSD bandpower + DE (Delta, Theta, Alpha, Beta, Gamma), broadband DE, and asymmetry differences in both `epochs` and `tabular` modes, skipping cleanly when occipital channels are absent.
- Created `configs/04_frontal_temporal_parietal_occipital.yaml` enabling `frontal`, `temporal`, `parietal`, and `occipital` with identical DSP, CV, and model settings as Stages 1–3.
- Preserved `src/core/*`, `frontal.py`, `temporal.py`, `parietal.py`, earlier configs, and kept `central.py` and `fusion.py` as stubs.

### 2026-12-31 15:01:25 +05:30 — Stage 4 Unit Tests Added (`tests/test_pipeline.py`)
- Updated stub-skip assertion to check only Stage 5 (`CentralRegionPlugin`).
- Added `test_occipital_epochs_and_asymmetry_pairs`, `test_occipital_tabular_bandpower_dataframe`, `test_missing_occipital_channels_keeps_stages1_2_3_healthy`, and `test_run_from_config_stage4`.

### 2026-12-31 15:02:16 +05:30 — Stage 4 Verification Passed (Stopped After Stage 4)
- Ran `python -m pytest -q`: `19 passed, 1 warning in 25.96s` (only warning is upstream `anyio` `CallSpec2` deprecation notice).
- Ran `python -m src.core.cv_runner --config` on all four stages (`LeaveOneGroupOut`, `n_groups=6`):
  - `01_frontal`: `96` features → all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
  - `02_frontal_temporal`: `128` features (`+32` temporal) → all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
  - `03_frontal_temporal_parietal`: `171` features (`+43` parietal) → all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
  - `04_frontal_temporal_parietal_occipital`: `214` features (`+43` occipital from `O1, O2, OZ` + `O2-O1`) → all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
- Updated `reports/region_ablation.md` with Stage 4 rows alongside Stages 1–3.
- **Stopped after Stage 4** as requested; `central.py` and `fusion.py` remain unimplemented stubs.

---

### 2026-12-31 15:08:29 +05:30 — Stage 5 & Fusion Implementation Started
- Implemented `src/regions/central.py` (`CentralRegionPlugin`, `stage=5`, `implemented=True`):
  - Target channels: `C3`, `C4`, `CZ`, `C1`, `C2`, `FC3`, `FC4`, `FCZ`, `C5`, `C6` (case-insensitive).
  - Homologous asymmetry pairs (right − left): `C4-C3`, `C2-C1`, `C6-C5`, `FC4-FC3`.
  - Extracts per-channel Welch PSD bandpower + DE (Delta, Theta, Alpha, Beta, Gamma), broadband DE, and asymmetry differences in both `epochs` and `tabular` modes, skipping cleanly when central channels are absent.
- Created `configs/05_all_regions.yaml` enabling all 5 regions (`frontal`, `temporal`, `parietal`, `occipital`, `central`) with identical DSP, CV, and model settings as Stages 1–4.
- Implemented `src/fusion.py`:
  - **Early fusion:** Concatenates active region feature matrices strictly inside each CV fold before `SimpleImputer` → `StandardScaler` → optional `SelectKBest` → classifier.
  - **Late fusion (probability voting):** Fits a separate in-fold pipeline per active region and averages class probabilities (`predict_proba`), gracefully falling back to available regions when any lobe is skipped.
  - Added CLI: `python -m src.fusion --config configs/05_all_regions.yaml --mode both`.
- Preserved `src/core/*`, `frontal.py`, `temporal.py`, `parietal.py`, `occipital.py`, and all earlier configs.

### 2026-12-31 15:09:10 +05:30 — Stage 5 & Fusion Tests Added (`tests/test_pipeline.py`)
- Updated Muse-like partial-channel test to assert `parietal`, `occipital`, and `central` all skip cleanly now that all 5 plugins are implemented.
- Added `test_central_epochs_and_asymmetry_pairs`, `test_central_tabular_bandpower_dataframe`, `test_missing_central_channels_keeps_stages1_to_4_healthy`, `test_fusion_early_and_late_all_regions`, and `test_fusion_fallback_muse_two_regions_only`.

### 2026-12-31 15:10:56 +05:30 — Full 5-Stage + Fusion Verification Passed (Build Complete)
- Ran `python -m pytest -q`: `24 passed, 1 warning in 43.79s` (only warning is upstream `anyio` `CallSpec2` deprecation notice).
- Ran `python -m src.core.cv_runner` across Stages 1–5 (`LeaveOneGroupOut`, `n_groups=6`):
  - `01_frontal`: `96` features → all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
  - `02_frontal_temporal`: `128` features (`+32` temporal) → all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
  - `03_frontal_temporal_parietal`: `171` features (`+43` parietal) → all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
  - `04_frontal_temporal_parietal_occipital`: `214` features (`+43` occipital) → all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
  - `05_all_regions`: `257` features (`+43` central from `C3, C4, CZ` + `C4-C3`) → all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
- Ran `python -m src.fusion --config configs/05_all_regions.yaml --mode both`:
  - **Early Fusion** (`257` features): all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
  - **Late Fusion** (`257` features across 5 per-region pipelines): all 3 models `bal_acc=1.0000`, `macro_f1=1.0000`, `subj_bal_acc=1.0000 +/- 0.0000`.
- Updated `reports/region_ablation.md` with the complete Stage 1–5 + Early/Late Fusion ablation table.
- All 5 cortical lobes and both fusion strategies are complete and verified.

---

### 2026-12-31 15:16:00 +05:30 — Pushed Repository to GitHub (`santhoshrictor/dream-catcher`)
- Added `.gitignore` (`__pycache__/`, `.pytest_cache/`, virtualenvs, `.env`, build artifacts).
- Created public GitHub repository: `https://github.com/santhoshrictor/dream-catcher`.
- Uploaded full Stage 1–5 + Multi-Region Fusion repository (`SPEC.md`, `DOCUMENTATION.md`, `requirements.txt`, `.gitignore`, `configs/*`, `src/*`, `tests/*`, `reports/*`) to branch `main` via GitHub Contents API (`gh`).
