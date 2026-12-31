# Team Astral Nova — NeuroHack / Shaastra 2027 Specification

## 1. Mission & Scope
Software-only EEG emotion and stress detection pipeline built with a **region-wise (lobe-by-lobe) modular architecture**.

- **Current Milestone:** **Stage 1 — Frontal Lobe** (stop here for verification before implementing Stages 2–5 or `fusion.py`).
- **Planned Stages:**
  - **Stage 1 (Implemented):** Frontal lobe (`FP1`, `FP2`, `AF7`, `AF8`, `F3`, `F4`, `FZ`, `F7`, `F8`) + homologous asymmetry pairs.
  - **Stage 2 (Stub):** Temporal lobe (`T3`/`T7`, `T4`/`T8`, `T5`/`P7`, `T6`/`P8`, `TP9`, `TP10`).
  - **Stage 3 (Stub):** Parietal lobe (`P3`, `P4`, `PZ`).
  - **Stage 4 (Stub):** Occipital lobe (`O1`, `O2`).
  - **Stage 5 (Stub):** Central lobe (`C3`, `C4`, `CZ`).
  - **Fusion (Stub):** Early feature concatenation and late probability voting (wired after Stage 1).

## 2. Hard Constraints
1. **Software-Only Protocol:** Zero hardware drivers, serial/Bluetooth libraries, or live acquisition dependencies.
2. **No Pretrained Weights:** Zero `.pt`, `.pth`, `.ckpt`, or `.onnx` checkpoints and zero external model downloads; all models train strictly from scratch.
3. **Zero Data Leakage:**
   - All imputers (`SimpleImputer`), scalers (`StandardScaler`), feature selectors (`SelectKBest` with `mutual_info_classif`), and classifiers are fit **strictly inside** each cross-validation fold via `sklearn.pipeline.Pipeline`.
   - Subject/group-aware CV (`LeaveOneGroupOut` when `n_groups <= 6`, else `GroupKFold(n_splits=min(5, n_groups))`) is always preferred whenever `groups` are provided.
   - `StratifiedKFold` is used only when `groups is None`, and explicitly flagged as non-grouped.
4. **Safe Channel Degradation:** If incoming montages omit channels for a region (e.g., 4-channel Muse-like `TP9`, `AF7`, `AF8`, `TP10`), missing channels/pairs/regions are skipped cleanly with descriptive metadata instead of raising errors.
5. **Standard Dependencies Only:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `mne`, `joblib`, `matplotlib`, `pyyaml` (optional `streamlit` only for a future `app.py`).

## 3. Architecture Overview

```text
astral-nova-neurohack/
├── SPEC.md
├── DOCUMENTATION.md           # Chronological engineering log with date/time stamps
├── requirements.txt
├── configs/
│   ├── 01_frontal.yaml        # Stage 1 active config
│   ├── 02_frontal_temporal.yaml
│   └── 03_all_regions.yaml
├── src/
│   ├── core/
│   │   ├── io_adapters.py     # Inspect & normalize CSV/Parquet, NPZ, MAT/H5, EDF/BDF/FIF/SET/VHDR
│   │   ├── dsp.py             # Bandpass (1-45 Hz), 50 Hz notch, zero-phase filtfilt, Welch PSD, DE
│   │   └── cv_runner.py       # Leakage-free GroupKFold/LOSO runner + CLI
│   ├── regions/
│   │   ├── base.py            # RegionPlugin ABC + case-insensitive 10-20 matching
│   │   ├── frontal.py         # Stage 1 (FULL)
│   │   ├── temporal.py        # Stage 2 (STUB)
│   │   ├── parietal.py        # Stage 3 (STUB)
│   │   ├── occipital.py       # Stage 4 (STUB)
│   │   └── central.py         # Stage 5 (STUB)
│   └── fusion.py              # Early/late fusion (STUB)
├── tests/
│   └── test_pipeline.py
└── reports/
    └── region_ablation.md
```

## 4. Data Bundle Contract
`io_adapters.load_bundle(path, ...)` normalizes supported datasets into a `DataBundle` dataclass with:
- `mode`: `"epochs"` or `"tabular"`
- `X_epochs`: `np.ndarray` of shape `(n_epochs, n_channels, n_times)` or `None`
- `X_table`: `pd.DataFrame` or `None`
- `ch_names`: `list[str]`
- `sfreq`: `float | None`
- `y`: `np.ndarray | None`
- `groups`: `np.ndarray | None`
- `metadata`: `dict[str, Any]`

## 5. Signal Processing Defaults (India Powerline)
- **Bandpass:** 4th-order Butterworth, `1.0–45.0 Hz`, zero-phase (`scipy.signal.filtfilt`), clamped safely below Nyquist (`0.5 * fs`).
- **Notch:** `50.0 Hz` IIR notch (`Q=30.0`), zero-phase (`filtfilt`), automatically skipped if `notch_freq >= Nyquist`.
- **Frequency Bands:**
  - Delta: `0.5–4.0 Hz`
  - Theta: `4.0–8.0 Hz`
  - Alpha: `8.0–13.0 Hz`
  - Beta: `13.0–30.0 Hz`
  - Gamma: `30.0–45.0 Hz`
- **Features per Channel:** Welch PSD bandpower (integrated via `np.trapezoid` with `scipy.integrate` fallback) + Differential Entropy (`0.5 * log(2 * pi * e * max(var, eps))` and log-bandpower DE proxy per band).
- **Frontal Asymmetry Pairs (Right − Left):** `F4 - F3`, `AF8 - AF7`, `FP2 - FP1`, `F8 - F7` (computed only when both channels of a pair are present).
