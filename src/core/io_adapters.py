"""Input inspection and normalization adapters for EEG datasets.

Supported formats:
- Tabular: CSV, Parquet
- Array archives: NPZ
- MATLAB / HDF5: MAT, H5, HDF5
- Neuroimaging / MNE formats: EDF, BDF, FIF, SET, VHDR

All loaders normalize inputs into a common ``DataBundle`` contract with
``mode`` in ``{"epochs", "tabular"}``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

LABEL_CANDIDATES = (
    "label",
    "labels",
    "target",
    "class",
    "emotion",
    "stress",
    "valence",
    "arousal",
    "y",
)
GROUP_CANDIDATES = (
    "subject",
    "subject_id",
    "sub",
    "sub_id",
    "participant",
    "participant_id",
    "group",
    "groups",
    "session",
    "user_id",
)
MNE_EXTENSIONS = {".edf", ".bdf", ".fif", ".set", ".vhdr"}
TABULAR_EXTENSIONS = {".csv", ".parquet"}
MAT_H5_EXTENSIONS = {".mat", ".h5", ".hdf5"}


@dataclass
class DataBundle:
    """Normalized dataset representation consumed by region plugins and CV."""

    mode: str  # "epochs" or "tabular"
    ch_names: list[str]
    sfreq: float | None = None
    X_epochs: np.ndarray | None = None  # (n_epochs, n_channels, n_times)
    X_table: pd.DataFrame | None = None  # (n_samples, n_features)
    y: np.ndarray | None = None
    groups: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in {"epochs", "tabular"}:
            raise ValueError(f"Unsupported mode {self.mode!r}; expected 'epochs' or 'tabular'.")
        if self.mode == "epochs" and self.X_epochs is None:
            raise ValueError("X_epochs must be provided when mode='epochs'.")
        if self.mode == "tabular" and self.X_table is None:
            raise ValueError("X_table must be provided when mode='tabular'.")


def _find_candidate_columns(columns: list[str], candidates: tuple[str, ...]) -> list[str]:
    matches: list[str] = []
    for col in columns:
        low = col.strip().lower()
        if any(low == c or c in low for c in candidates):
            matches.append(col)
    return matches


def inspect_file(path: str | Path, verbose: bool = True) -> dict[str, Any]:
    """Inspect a dataset file and summarize structure, shapes, dtypes, NaNs, and candidate keys.

    Parameters
    ----------
    path:
        Path to the dataset file.
    verbose:
        When True, prints a concise human-readable summary.

    Returns
    -------
    dict
        Structured inspection report dictionary.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    ext = file_path.suffix.lower()
    report: dict[str, Any] = {
        "path": str(file_path),
        "file_type": ext.lstrip(".") or "unknown",
        "items": {},
        "candidate_label_cols": [],
        "candidate_group_cols": [],
    }

    if ext in TABULAR_EXTENSIONS:
        df = pd.read_csv(file_path) if ext == ".csv" else pd.read_parquet(file_path)
        cols = list(df.columns)
        report["shape"] = df.shape
        report["items"] = {
            col: {
                "dtype": str(df[col].dtype),
                "nan_count": int(df[col].isna().sum()),
            }
            for col in cols
        }
        report["candidate_label_cols"] = _find_candidate_columns(cols, LABEL_CANDIDATES)
        report["candidate_group_cols"] = _find_candidate_columns(cols, GROUP_CANDIDATES)

    elif ext == ".npz":
        with np.load(file_path, allow_pickle=True) as archive:
            keys = list(archive.files)
            for key in keys:
                arr = archive[key]
                nan_count = int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
                report["items"][key] = {
                    "shape": tuple(arr.shape),
                    "dtype": str(arr.dtype),
                    "nan_count": nan_count,
                }
            report["candidate_label_cols"] = _find_candidate_columns(keys, LABEL_CANDIDATES)
            report["candidate_group_cols"] = _find_candidate_columns(keys, GROUP_CANDIDATES)

    elif ext == ".mat":
        mat_data = loadmat(file_path, squeeze_me=True, struct_as_record=False)
        keys = [k for k in mat_data.keys() if not k.startswith("__")]
        for key in keys:
            val = mat_data[key]
            if isinstance(val, np.ndarray):
                nan_count = int(np.isnan(val).sum()) if np.issubdtype(val.dtype, np.floating) else 0
                report["items"][key] = {
                    "shape": tuple(val.shape),
                    "dtype": str(val.dtype),
                    "nan_count": nan_count,
                }
            else:
                report["items"][key] = {
                    "shape": None,
                    "dtype": type(val).__name__,
                    "nan_count": 0,
                }
        report["candidate_label_cols"] = _find_candidate_columns(keys, LABEL_CANDIDATES)
        report["candidate_group_cols"] = _find_candidate_columns(keys, GROUP_CANDIDATES)

    elif ext in {".h5", ".hdf5"}:
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Reading .h5/.hdf5 files requires optional dependency 'h5py'. "
                "Install it or convert the dataset to .npz/.csv."
            ) from exc

        keys: list[str] = []
        with h5py.File(file_path, "r") as hf:
            def _visitor(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    keys.append(name)
                    arr = np.asarray(obj)
                    nan_count = (
                        int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
                    )
                    report["items"][name] = {
                        "shape": tuple(obj.shape),
                        "dtype": str(obj.dtype),
                        "nan_count": nan_count,
                    }

            hf.visititems(_visitor)
        report["candidate_label_cols"] = _find_candidate_columns(keys, LABEL_CANDIDATES)
        report["candidate_group_cols"] = _find_candidate_columns(keys, GROUP_CANDIDATES)

    elif ext in MNE_EXTENSIONS:
        raw = _read_mne_raw(file_path)
        data = raw.get_data()
        report["shape"] = tuple(data.shape)
        report["sfreq"] = float(raw.info["sfreq"])
        report["ch_names"] = list(raw.ch_names)
        report["items"] = {
            "raw_eeg": {
                "shape": tuple(data.shape),
                "dtype": str(data.dtype),
                "nan_count": int(np.isnan(data).sum()),
            }
        }
    else:
        raise ValueError(
            f"Unsupported file extension {ext!r}. Supported: CSV/Parquet, NPZ, MAT/H5, "
            "EDF/BDF/FIF/SET/VHDR."
        )

    if verbose:
        print(f"File: {report['path']} (type={report['file_type']})")
        if "shape" in report:
            print(f"Shape: {report['shape']}")
        if "sfreq" in report:
            print(f"Sampling rate: {report['sfreq']} Hz | Channels: {len(report.get('ch_names', []))}")
        print(f"Candidate label keys/cols: {report['candidate_label_cols']}")
        print(f"Candidate group keys/cols: {report['candidate_group_cols']}")
        for name, info in report["items"].items():
            shape_str = f"shape={info['shape']}, " if "shape" in info else ""
            print(f"  - {name}: {shape_str}dtype={info['dtype']}, nan_count={info['nan_count']}")

    return report


def _read_mne_raw(file_path: Path) -> Any:
    import mne

    ext = file_path.suffix.lower()
    if ext == ".edf":
        return mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    if ext == ".bdf":
        return mne.io.read_raw_bdf(file_path, preload=True, verbose=False)
    if ext == ".fif":
        return mne.io.read_raw_fif(file_path, preload=True, verbose=False)
    if ext == ".set":
        return mne.io.read_raw_eeglab(file_path, preload=True, verbose=False)
    if ext == ".vhdr":
        return mne.io.read_raw_brainvision(file_path, preload=True, verbose=False)
    raise ValueError(f"Unsupported MNE extension: {ext!r}")


def _extract_array_key(mapping: dict[str, Any], preferred: tuple[str, ...]) -> str | None:
    lower_map = {k.lower(): k for k in mapping.keys()}
    for candidate in preferred:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


def load_bundle(
    path: str | Path,
    label_col: str | None = None,
    group_col: str | None = None,
    epoch_key: str | None = None,
    sfreq: float | None = None,
    ch_names: list[str] | None = None,
    epoch_duration_sec: float = 2.0,
) -> DataBundle:
    """Load and normalize a supported EEG file into a ``DataBundle``."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    ext = file_path.suffix.lower()

    if ext in TABULAR_EXTENSIONS:
        df = pd.read_csv(file_path) if ext == ".csv" else pd.read_parquet(file_path)
        cols = list(df.columns)
        resolved_label = label_col or next(
            iter(_find_candidate_columns(cols, LABEL_CANDIDATES)), None
        )
        resolved_group = group_col or next(
            iter(_find_candidate_columns(cols, GROUP_CANDIDATES)), None
        )
        y = df[resolved_label].to_numpy() if resolved_label in df.columns else None
        groups = df[resolved_group].to_numpy() if resolved_group in df.columns else None
        drop_cols = [c for c in (resolved_label, resolved_group) if c and c in df.columns]
        feature_df = df.drop(columns=drop_cols)
        return DataBundle(
            mode="tabular",
            X_table=feature_df,
            ch_names=list(feature_df.columns),
            sfreq=sfreq,
            y=y,
            groups=groups,
            metadata={
                "source_path": str(file_path),
                "file_type": ext.lstrip("."),
                "label_col": resolved_label,
                "group_col": resolved_group,
            },
        )

    if ext == ".npz":
        with np.load(file_path, allow_pickle=True) as archive:
            data = {k: archive[k] for k in archive.files}
        return _bundle_from_mapping(
            data,
            source_path=str(file_path),
            file_type="npz",
            label_col=label_col,
            group_col=group_col,
            epoch_key=epoch_key,
            sfreq=sfreq,
            ch_names=ch_names,
        )

    if ext == ".mat":
        mat_data = loadmat(file_path, squeeze_me=True, struct_as_record=False)
        data = {k: v for k, v in mat_data.items() if not k.startswith("__")}
        return _bundle_from_mapping(
            data,
            source_path=str(file_path),
            file_type="mat",
            label_col=label_col,
            group_col=group_col,
            epoch_key=epoch_key,
            sfreq=sfreq,
            ch_names=ch_names,
        )

    if ext in {".h5", ".hdf5"}:
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Reading .h5/.hdf5 files requires optional dependency 'h5py'."
            ) from exc
        data = {}
        with h5py.File(file_path, "r") as hf:
            def _collect(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    data[name] = np.asarray(obj)

            hf.visititems(_collect)
        return _bundle_from_mapping(
            data,
            source_path=str(file_path),
            file_type=ext.lstrip("."),
            label_col=label_col,
            group_col=group_col,
            epoch_key=epoch_key,
            sfreq=sfreq,
            ch_names=ch_names,
        )

    if ext in MNE_EXTENSIONS:
        raw = _read_mne_raw(file_path)
        fs = float(sfreq or raw.info["sfreq"])
        names = list(ch_names or raw.ch_names)
        raw_data = raw.get_data()  # (n_channels, n_times)
        win = max(1, int(round(epoch_duration_sec * fs)))
        n_epochs = raw_data.shape[1] // win
        if n_epochs == 0:
            raise ValueError(
                f"Recording is shorter than one epoch ({raw_data.shape[1]} samples < {win})."
            )
        trimmed = raw_data[:, : n_epochs * win]
        epochs = trimmed.reshape(raw_data.shape[0], n_epochs, win).transpose(1, 0, 2)
        return DataBundle(
            mode="epochs",
            X_epochs=epochs,
            ch_names=names,
            sfreq=fs,
            y=None,
            groups=None,
            metadata={
                "source_path": str(file_path),
                "file_type": ext.lstrip("."),
                "epoch_duration_sec": epoch_duration_sec,
            },
        )

    raise ValueError(f"Unsupported file extension: {ext!r}")


def _bundle_from_mapping(
    data: dict[str, Any],
    source_path: str,
    file_type: str,
    label_col: str | None = None,
    group_col: str | None = None,
    epoch_key: str | None = None,
    sfreq: float | None = None,
    ch_names: list[str] | None = None,
) -> DataBundle:
    x_key = epoch_key or _extract_array_key(data, ("x_epochs", "epochs", "x", "data", "eeg"))
    if x_key is None or x_key not in data:
        raise ValueError(f"Could not find EEG array key in {list(data.keys())}.")

    X = np.asarray(data[x_key], dtype=float)
    if X.ndim == 2:
        X = X[np.newaxis, :, :]
    if X.ndim != 3:
        raise ValueError(f"Expected 3D epochs array (n_epochs, n_channels, n_times), got {X.shape}.")

    y_key = label_col or _extract_array_key(data, LABEL_CANDIDATES)
    g_key = group_col or _extract_array_key(data, GROUP_CANDIDATES)
    fs_key = _extract_array_key(data, ("sfreq", "fs", "sample_rate", "sampling_rate"))
    ch_key = _extract_array_key(data, ("ch_names", "channels", "channel_names"))

    resolved_fs = float(sfreq if sfreq is not None else (np.asarray(data[fs_key]).item() if fs_key else 128.0))
    if ch_names is not None:
        resolved_ch = list(ch_names)
    elif ch_key is not None:
        resolved_ch = [str(c) for c in np.asarray(data[ch_key]).tolist()]
    else:
        resolved_ch = [f"CH{i}" for i in range(X.shape[1])]

    return DataBundle(
        mode="epochs",
        X_epochs=X,
        ch_names=resolved_ch,
        sfreq=resolved_fs,
        y=np.asarray(data[y_key]) if y_key and y_key in data else None,
        groups=np.asarray(data[g_key]) if g_key and g_key in data else None,
        metadata={
            "source_path": source_path,
            "file_type": file_type,
            "epoch_key": x_key,
            "label_key": y_key,
            "group_key": g_key,
        },
    )


def make_synthetic_epochs_bundle(
    n_epochs: int = 48,
    n_channels: int = 8,
    n_times: int = 300,
    sfreq: float = 150.0,
    n_subjects: int = 6,
    n_classes: int = 2,
    ch_names: list[str] | None = None,
    random_state: int = 42,
) -> DataBundle:
    """Generate a reproducible synthetic 3D EEG bundle with class-dependent spectral contrast.

    Class 0 has stronger alpha (8–13 Hz) power on left frontal channels;
    class 1 has elevated beta (13–30 Hz) and right frontal asymmetry, simulating
    a lightweight emotion/stress contrast without any external data or weights.
    """
    rng = np.random.default_rng(random_state)
    default_chs = ["Fp1", "Fp2", "AF7", "AF8", "F3", "F4", "TP9", "TP10"]
    names = list(ch_names) if ch_names is not None else default_chs[:n_channels]
    if len(names) < n_channels:
        names.extend([f"CH{i}" for i in range(len(names), n_channels)])
    names = names[:n_channels]

    t = np.arange(n_times, dtype=float) / sfreq
    X = np.zeros((n_epochs, n_channels, n_times), dtype=float)
    groups = np.array([i % n_subjects for i in range(n_epochs)], dtype=int)
    # Assign balanced classes within each subject so LeaveOneGroupOut evaluates all classes.
    y = np.array([(i // n_subjects) % n_classes for i in range(n_epochs)], dtype=int)

    for i in range(n_epochs):
        cls = y[i]
        subj_offset = 0.1 * (groups[i] - n_subjects / 2.0)
        for ch_idx, ch_name in enumerate(names):
            ch_up = ch_name.upper()
            is_right = any(tag in ch_up for tag in ("2", "4", "8", "10"))
            phase = rng.uniform(0, 2 * np.pi, size=3)

            alpha_amp = (1.6 if cls == 0 else 0.7) * (1.2 if not is_right else 0.8)
            beta_amp = (0.6 if cls == 0 else 1.8) * (1.25 if is_right else 0.85)
            theta_amp = 0.8 + (0.25 if cls == 1 else 0.0)

            sig = (
                theta_amp * np.sin(2 * np.pi * 6.0 * t + phase[0])
                + alpha_amp * np.sin(2 * np.pi * 10.5 * t + phase[1])
                + beta_amp * np.sin(2 * np.pi * 20.0 * t + phase[2])
                + subj_offset
                + rng.normal(0.0, 0.35, size=n_times)
            )
            X[i, ch_idx, :] = sig

    return DataBundle(
        mode="epochs",
        X_epochs=X,
        ch_names=names,
        sfreq=float(sfreq),
        y=y,
        groups=groups,
        metadata={"source": "synthetic", "random_state": random_state},
    )


def make_synthetic_tabular_bundle(
    n_samples: int = 48,
    n_subjects: int = 6,
    ch_names: list[str] | None = None,
    random_state: int = 42,
) -> DataBundle:
    """Generate a reproducible synthetic tabular bandpower DataFrame bundle."""
    rng = np.random.default_rng(random_state)
    channels = list(ch_names) if ch_names is not None else ["Fp1", "Fp2", "AF7", "AF8", "F3", "F4", "TP9", "TP10"]
    bands = ("delta", "theta", "alpha", "beta", "gamma")
    groups = np.array([i % n_subjects for i in range(n_samples)], dtype=int)
    y = np.array([(i // n_subjects) % 2 for i in range(n_samples)], dtype=int)

    cols: dict[str, np.ndarray] = {}
    for ch in channels:
        for band in bands:
            shift = 0.0
            if band == "alpha":
                shift = -0.8
            elif band == "beta":
                shift = 0.9
            base = rng.lognormal(mean=0.2, sigma=0.35, size=n_samples)
            cols[f"{ch}_{band}_power"] = np.clip(base + shift * (y - 0.5), 1e-4, None)
            cols[f"{ch}_{band}_de"] = 0.5 * np.log(2.0 * np.pi * np.e * cols[f"{ch}_{band}_power"])

    return DataBundle(
        mode="tabular",
        X_table=pd.DataFrame(cols),
        ch_names=channels,
        sfreq=None,
        y=y,
        groups=groups,
        metadata={"source": "synthetic_tabular", "random_state": random_state},
    )
