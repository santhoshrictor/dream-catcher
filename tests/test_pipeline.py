"""Stage 1 verification tests for Team Astral Nova (`astral-nova-neurohack`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.cv_runner import build_pipeline, evaluate_models, resolve_cv_splitter, run_from_config
from src.core.dsp import bandpower_and_de, clean_epochs
from src.core.io_adapters import (
    inspect_file,
    load_bundle,
    make_synthetic_epochs_bundle,
    make_synthetic_tabular_bundle,
)
from src.fusion import evaluate_fusion, extract_region_features, fuse_early, fuse_late_proba, run_fusion_from_config
from src.regions import (
    CentralRegionPlugin,
    FrontalRegionPlugin,
    OccipitalRegionPlugin,
    ParietalRegionPlugin,
    TemporalRegionPlugin,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dsp_clean_and_bandpower_nyquist_guard() -> None:
    bundle = make_synthetic_epochs_bundle(n_epochs=4, n_channels=8, n_times=300, sfreq=150.0)
    assert bundle.X_epochs is not None
    cleaned = clean_epochs(bundle.X_epochs, fs=150.0, l_freq=1.0, h_freq=45.0, notch_freq=50.0)
    assert cleaned.shape == bundle.X_epochs.shape
    assert np.all(np.isfinite(cleaned))

    # Sampling rate where notch_freq (50 Hz) >= Nyquist (40 Hz) must safely skip notch.
    low_fs_cleaned = clean_epochs(bundle.X_epochs, fs=80.0, l_freq=1.0, h_freq=45.0, notch_freq=50.0)
    assert low_fs_cleaned.shape == bundle.X_epochs.shape
    assert np.all(np.isfinite(low_fs_cleaned))

    feats = bandpower_and_de(cleaned[0, 0, :], fs=150.0)
    assert set(feats["bandpower"].keys()) == {"delta", "theta", "alpha", "beta", "gamma"}
    assert set(feats["de"].keys()) == {"delta", "theta", "alpha", "beta", "gamma"}
    assert all(np.isfinite(v) for v in feats["bandpower"].values())
    assert all(np.isfinite(v) for v in feats["de"].values())


def test_frontal_epochs_pipeline_synthetic_48_8_300() -> None:
    bundle = make_synthetic_epochs_bundle(
        n_epochs=48,
        n_channels=8,
        n_times=300,
        sfreq=150.0,
        n_subjects=6,
        ch_names=["Fp1", "Fp2", "AF7", "AF8", "F3", "F4", "TP9", "TP10"],
    )
    assert bundle.X_epochs is not None and bundle.X_epochs.shape == (48, 8, 300)

    cleaned = clean_epochs(bundle.X_epochs, fs=150.0)
    bundle.X_epochs = cleaned

    plugin = FrontalRegionPlugin()
    out = plugin.extract(bundle)
    assert not out.skipped
    assert out.features.shape[0] == 48
    assert out.info["matched_channels"] == ["AF7", "AF8", "F3", "F4", "FP1", "FP2"]
    assert set(out.info["asymmetry_pairs"]) == {"F4-F3", "AF8-AF7", "FP2-FP1"}

    assert bundle.y is not None
    res = evaluate_models(
        X=out.features,
        y=bundle.y,
        groups=bundle.groups,
        models=["logreg", "random_forest", "hist_gbdt"],
        use_feature_selection=True,
        select_k_best=12,
    )
    assert res["is_grouped"] is True
    assert "LeaveOneGroupOut" in res["cv_strategy"]
    for m in ("logreg", "random_forest", "hist_gbdt"):
        assert 0.0 <= res["models"][m]["balanced_accuracy"] <= 1.0
        assert 0.0 <= res["models"][m]["macro_f1"] <= 1.0
        assert len(res["models"][m]["per_subject"]) == 6


def test_frontal_tabular_bandpower_dataframe() -> None:
    bundle = make_synthetic_tabular_bundle(
        n_samples=48,
        n_subjects=6,
        ch_names=["Fp1", "Fp2", "AF7", "AF8", "F3", "F4", "TP9", "TP10"],
    )
    assert bundle.X_table is not None

    plugin = FrontalRegionPlugin()
    out = plugin.extract(bundle)
    assert not out.skipped
    assert out.features.shape[0] == 48
    assert not any("TP9" in c or "TP10" in c for c in out.features.columns)
    assert any(c.startswith("ASYM_F4_minus_F3_") for c in out.features.columns)
    assert any(c.startswith("ASYM_AF8_minus_AF7_") for c in out.features.columns)
    assert any(c.startswith("ASYM_FP2_minus_FP1_") for c in out.features.columns)


def test_partial_channel_fallback_muse_like_and_missing_frontal() -> None:
    muse_bundle = make_synthetic_epochs_bundle(
        n_epochs=16,
        n_channels=4,
        n_times=300,
        sfreq=150.0,
        n_subjects=4,
        ch_names=["TP9", "AF7", "AF8", "TP10"],
    )
    frontal = FrontalRegionPlugin()
    out = frontal.extract(muse_bundle)
    assert not out.skipped
    assert out.info["matched_channels"] == ["AF7", "AF8"]
    assert out.info["asymmetry_pairs"] == ["AF8-AF7"]

    no_frontal_bundle = make_synthetic_epochs_bundle(
        n_epochs=12,
        n_channels=2,
        n_times=300,
        sfreq=150.0,
        n_subjects=3,
        ch_names=["TP9", "TP10"],
    )
    out_skip = frontal.extract(no_frontal_bundle)
    assert out_skip.skipped is True
    assert out_skip.features.shape[1] == 0

    # All 5 regions are now implemented; Muse-like montage skips parietal/occipital/central cleanly.
    for missing_cls in (ParietalRegionPlugin, OccipitalRegionPlugin, CentralRegionPlugin):
        missing_out = missing_cls().extract(muse_bundle)
        assert missing_out.skipped is True


def test_no_leakage_pipeline_and_cv_fallback() -> None:
    pipe = build_pipeline("logreg", n_features=20, use_feature_selection=True, select_k_best=8)
    step_names = [name for name, _ in pipe.steps]
    assert step_names == ["imputer", "scaler", "selector", "clf"]

    # Confirm non-grouped fallback is explicitly flagged when groups=None.
    y = np.array([0, 1] * 24)
    _, name_nogrp, is_grouped = resolve_cv_splitter(y, groups=None)
    assert is_grouped is False
    assert "NON-GROUPED" in name_nogrp

    # Confirm >6 groups switches to GroupKFold.
    groups_8 = np.array([i % 8 for i in range(48)])
    _, name_gkf, is_grouped_8 = resolve_cv_splitter(y, groups=groups_8, loso_threshold=6, max_group_splits=5)
    assert is_grouped_8 is True
    assert "GroupKFold" in name_gkf


def test_io_adapters_inspect_and_load_csv_npz(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample_bandpower.csv"
    df = pd.DataFrame(
        {
            "subject_id": [0, 0, 1, 1],
            "label": [0, 1, 0, 1],
            "AF7_alpha_bp": [1.0, 0.5, 1.2, 0.4],
            "AF8_alpha_bp": [0.9, 0.6, 1.1, 0.5],
        }
    )
    df.to_csv(csv_path, index=False)
    report = inspect_file(csv_path, verbose=False)
    assert report["file_type"] == "csv"
    assert "label" in report["candidate_label_cols"]
    assert "subject_id" in report["candidate_group_cols"]

    csv_bundle = load_bundle(csv_path)
    assert csv_bundle.mode == "tabular"
    assert csv_bundle.y is not None and csv_bundle.groups is not None

    npz_path = tmp_path / "sample_epochs.npz"
    syn = make_synthetic_epochs_bundle(n_epochs=8, n_channels=4, n_times=150, sfreq=150.0)
    np.savez(
        npz_path,
        X_epochs=syn.X_epochs,
        y=syn.y,
        groups=syn.groups,
        sfreq=np.array(syn.sfreq),
        ch_names=np.array(syn.ch_names),
    )
    npz_report = inspect_file(npz_path, verbose=False)
    assert npz_report["file_type"] == "npz"
    npz_bundle = load_bundle(npz_path)
    assert npz_bundle.mode == "epochs"
    assert npz_bundle.X_epochs is not None and npz_bundle.X_epochs.shape == (8, 4, 150)


def test_run_from_config_stage1() -> None:
    cfg_path = REPO_ROOT / "configs" / "01_frontal.yaml"
    res = run_from_config(cfg_path)
    assert res["stage"] == "01_frontal"
    assert res["is_grouped"] is True
    assert res["regions"]["frontal"]["skipped"] is False


def test_temporal_epochs_muse_and_full_pairs() -> None:
    muse_bundle = make_synthetic_epochs_bundle(
        n_epochs=24,
        n_channels=4,
        n_times=300,
        sfreq=150.0,
        n_subjects=6,
        ch_names=["TP9", "AF7", "AF8", "TP10"],
    )
    temporal = TemporalRegionPlugin()
    t_out = temporal.extract(muse_bundle)
    assert not t_out.skipped
    assert t_out.features.shape[0] == 24
    assert t_out.info["matched_channels"] == ["TP10", "TP9"]
    assert t_out.info["asymmetry_pairs"] == ["TP10-TP9"]
    assert any(c.startswith("ASYM_TP10_minus_TP9_") for c in t_out.features.columns)

    # Full temporal / 10-10 alias channel set.
    full_t_bundle = make_synthetic_epochs_bundle(
        n_epochs=12,
        n_channels=6,
        n_times=300,
        sfreq=150.0,
        n_subjects=3,
        ch_names=["T3", "T4", "T7", "T8", "TP7", "TP8"],
    )
    full_out = temporal.extract(full_t_bundle)
    assert not full_out.skipped
    assert set(full_out.info["asymmetry_pairs"]) == {"T4-T3", "T8-T7", "TP8-TP7"}


def test_temporal_tabular_bandpower_dataframe() -> None:
    bundle = make_synthetic_tabular_bundle(
        n_samples=48,
        n_subjects=6,
        ch_names=["Fp1", "Fp2", "AF7", "AF8", "T7", "T8", "TP9", "TP10"],
    )
    out = TemporalRegionPlugin().extract(bundle)
    assert not out.skipped
    assert out.features.shape[0] == 48
    assert not any("Fp1" in c or "AF7" in c for c in out.features.columns)
    assert set(out.info["asymmetry_pairs"]) == {"TP10-TP9", "T8-T7"}


def test_missing_temporal_channels_keeps_stage1_healthy() -> None:
    frontal_only = make_synthetic_epochs_bundle(
        n_epochs=24,
        n_channels=4,
        n_times=300,
        sfreq=150.0,
        n_subjects=6,
        ch_names=["Fp1", "Fp2", "F3", "F4"],
    )
    t_out = TemporalRegionPlugin().extract(frontal_only)
    assert t_out.skipped is True
    assert t_out.features.shape[1] == 0

    f_out = FrontalRegionPlugin().extract(frontal_only)
    assert f_out.skipped is False
    assert f_out.features.shape[0] == 24

    cfg_path = REPO_ROOT / "configs" / "02_frontal_temporal.yaml"
    res = run_from_config(cfg_path, bundle=frontal_only)
    assert res["regions"]["frontal"]["skipped"] is False
    assert res["regions"]["temporal"]["skipped"] is True


def test_run_from_config_stage2() -> None:
    cfg_path = REPO_ROOT / "configs" / "02_frontal_temporal.yaml"
    res = run_from_config(cfg_path)
    assert res["stage"] == "02_frontal_temporal"
    assert res["is_grouped"] is True
    assert res["regions"]["frontal"]["skipped"] is False
    assert res["regions"]["temporal"]["skipped"] is False
    assert res["n_features"] > 96


def test_parietal_epochs_and_asymmetry_pairs() -> None:
    bundle = make_synthetic_epochs_bundle(
        n_epochs=24,
        n_channels=7,
        n_times=300,
        sfreq=150.0,
        n_subjects=6,
        ch_names=["P3", "P4", "Pz", "P1", "P2", "CP3", "CP4"],
    )
    out = ParietalRegionPlugin().extract(bundle)
    assert not out.skipped
    assert out.features.shape[0] == 24
    assert out.info["matched_channels"] == ["CP3", "CP4", "P1", "P2", "P3", "P4", "PZ"]
    assert set(out.info["asymmetry_pairs"]) == {"P4-P3", "P2-P1", "CP4-CP3"}
    assert any(c.startswith("ASYM_P4_minus_P3_") for c in out.features.columns)


def test_parietal_tabular_bandpower_dataframe() -> None:
    bundle = make_synthetic_tabular_bundle(
        n_samples=48,
        n_subjects=6,
        ch_names=["Fp1", "TP9", "P3", "P4", "Pz", "CP3", "CP4"],
    )
    out = ParietalRegionPlugin().extract(bundle)
    assert not out.skipped
    assert out.features.shape[0] == 48
    assert not any("Fp1" in c or "TP9" in c for c in out.features.columns)
    assert set(out.info["asymmetry_pairs"]) == {"P4-P3", "CP4-CP3"}


def test_missing_parietal_channels_keeps_stages1_2_healthy() -> None:
    ft_only = make_synthetic_epochs_bundle(
        n_epochs=24,
        n_channels=4,
        n_times=300,
        sfreq=150.0,
        n_subjects=6,
        ch_names=["AF7", "AF8", "TP9", "TP10"],
    )
    p_out = ParietalRegionPlugin().extract(ft_only)
    assert p_out.skipped is True
    assert p_out.features.shape[1] == 0

    cfg_path = REPO_ROOT / "configs" / "03_frontal_temporal_parietal.yaml"
    res = run_from_config(cfg_path, bundle=ft_only)
    assert res["regions"]["frontal"]["skipped"] is False
    assert res["regions"]["temporal"]["skipped"] is False
    assert res["regions"]["parietal"]["skipped"] is True


def test_run_from_config_stage3() -> None:
    cfg_path = REPO_ROOT / "configs" / "03_frontal_temporal_parietal.yaml"
    res = run_from_config(cfg_path)
    assert res["stage"] == "03_frontal_temporal_parietal"
    assert res["is_grouped"] is True
    assert res["regions"]["frontal"]["skipped"] is False
    assert res["regions"]["temporal"]["skipped"] is False
    assert res["regions"]["parietal"]["skipped"] is False
    assert res["n_features"] > 128


def test_occipital_epochs_and_asymmetry_pairs() -> None:
    bundle = make_synthetic_epochs_bundle(
        n_epochs=24,
        n_channels=8,
        n_times=300,
        sfreq=150.0,
        n_subjects=6,
        ch_names=["O1", "O2", "Oz", "PO3", "PO4", "POz", "PO7", "PO8"],
    )
    out = OccipitalRegionPlugin().extract(bundle)
    assert not out.skipped
    assert out.features.shape[0] == 24
    assert out.info["matched_channels"] == ["O1", "O2", "OZ", "PO3", "PO4", "PO7", "PO8", "POZ"]
    assert set(out.info["asymmetry_pairs"]) == {"O2-O1", "PO4-PO3", "PO8-PO7"}
    assert any(c.startswith("ASYM_O2_minus_O1_") for c in out.features.columns)


def test_occipital_tabular_bandpower_dataframe() -> None:
    bundle = make_synthetic_tabular_bundle(
        n_samples=48,
        n_subjects=6,
        ch_names=["Fp1", "TP9", "P3", "O1", "O2", "Oz", "PO3", "PO4"],
    )
    out = OccipitalRegionPlugin().extract(bundle)
    assert not out.skipped
    assert out.features.shape[0] == 48
    assert not any("Fp1" in c or "TP9" in c or "P3" in c for c in out.features.columns)
    assert set(out.info["asymmetry_pairs"]) == {"O2-O1", "PO4-PO3"}


def test_missing_occipital_channels_keeps_stages1_2_3_healthy() -> None:
    ftp_only = make_synthetic_epochs_bundle(
        n_epochs=24,
        n_channels=6,
        n_times=300,
        sfreq=150.0,
        n_subjects=6,
        ch_names=["AF7", "AF8", "TP9", "TP10", "P3", "P4"],
    )
    o_out = OccipitalRegionPlugin().extract(ftp_only)
    assert o_out.skipped is True
    assert o_out.features.shape[1] == 0

    cfg_path = REPO_ROOT / "configs" / "04_frontal_temporal_parietal_occipital.yaml"
    res = run_from_config(cfg_path, bundle=ftp_only)
    assert res["regions"]["frontal"]["skipped"] is False
    assert res["regions"]["temporal"]["skipped"] is False
    assert res["regions"]["parietal"]["skipped"] is False
    assert res["regions"]["occipital"]["skipped"] is True


def test_run_from_config_stage4() -> None:
    cfg_path = REPO_ROOT / "configs" / "04_frontal_temporal_parietal_occipital.yaml"
    res = run_from_config(cfg_path)
    assert res["stage"] == "04_frontal_temporal_parietal_occipital"
    assert res["is_grouped"] is True
    assert res["regions"]["frontal"]["skipped"] is False
    assert res["regions"]["temporal"]["skipped"] is False
    assert res["regions"]["parietal"]["skipped"] is False
    assert res["regions"]["occipital"]["skipped"] is False
    assert res["n_features"] > 171


def test_central_epochs_and_asymmetry_pairs() -> None:
    bundle = make_synthetic_epochs_bundle(
        n_epochs=24,
        n_channels=10,
        n_times=300,
        sfreq=150.0,
        n_subjects=6,
        ch_names=["C3", "C4", "Cz", "C1", "C2", "FC3", "FC4", "FCz", "C5", "C6"],
    )
    out = CentralRegionPlugin().extract(bundle)
    assert not out.skipped
    assert out.features.shape[0] == 24
    assert out.info["matched_channels"] == ["C1", "C2", "C3", "C4", "C5", "C6", "CZ", "FC3", "FC4", "FCZ"]
    assert set(out.info["asymmetry_pairs"]) == {"C4-C3", "C2-C1", "C6-C5", "FC4-FC3"}
    assert any(c.startswith("ASYM_C4_minus_C3_") for c in out.features.columns)


def test_central_tabular_bandpower_dataframe() -> None:
    bundle = make_synthetic_tabular_bundle(
        n_samples=48,
        n_subjects=6,
        ch_names=["Fp1", "TP9", "P3", "O1", "C3", "C4", "Cz", "FC3", "FC4"],
    )
    out = CentralRegionPlugin().extract(bundle)
    assert not out.skipped
    assert out.features.shape[0] == 48
    assert not any(k in c for c in out.features.columns for k in ("Fp1", "TP9", "P3", "O1"))
    assert set(out.info["asymmetry_pairs"]) == {"C4-C3", "FC4-FC3"}


def test_missing_central_channels_keeps_stages1_to_4_healthy() -> None:
    no_central = make_synthetic_epochs_bundle(
        n_epochs=24,
        n_channels=8,
        n_times=300,
        sfreq=150.0,
        n_subjects=6,
        ch_names=["AF7", "AF8", "TP9", "TP10", "P3", "P4", "O1", "O2"],
    )
    c_out = CentralRegionPlugin().extract(no_central)
    assert c_out.skipped is True
    assert c_out.features.shape[1] == 0

    cfg_path = REPO_ROOT / "configs" / "05_all_regions.yaml"
    res = run_from_config(cfg_path, bundle=no_central)
    assert res["regions"]["frontal"]["skipped"] is False
    assert res["regions"]["temporal"]["skipped"] is False
    assert res["regions"]["parietal"]["skipped"] is False
    assert res["regions"]["occipital"]["skipped"] is False
    assert res["regions"]["central"]["skipped"] is True


def test_fusion_early_and_late_all_regions() -> None:
    cfg_path = REPO_ROOT / "configs" / "05_all_regions.yaml"
    report = run_fusion_from_config(cfg_path, mode="both")
    assert report["stage"] == "05_all_regions"
    assert report["active_regions"] == ["frontal", "temporal", "parietal", "occipital", "central"]

    for mode in ("early", "late"):
        res = report["fusion_results"][mode]
        assert res["is_grouped"] is True
        assert "LeaveOneGroupOut" in res["cv_strategy"]
        for m in ("logreg", "random_forest", "hist_gbdt"):
            assert 0.0 <= res["models"][m]["balanced_accuracy"] <= 1.0
            assert 0.0 <= res["models"][m]["macro_f1"] <= 1.0
            assert len(res["models"][m]["per_subject"]) == 6

    # Direct helper checks.
    p_avg = fuse_late_proba(
        {"frontal": np.array([[0.8, 0.2]]), "temporal": np.array([[0.4, 0.6]])}
    )
    assert np.allclose(p_avg, np.array([[0.6, 0.4]]))


def test_fusion_fallback_muse_two_regions_only() -> None:
    muse_bundle = make_synthetic_epochs_bundle(
        n_epochs=24,
        n_channels=4,
        n_times=300,
        sfreq=150.0,
        n_subjects=6,
        ch_names=["TP9", "AF7", "AF8", "TP10"],
    )
    active_feats, reports = extract_region_features(
        muse_bundle,
        ["frontal", "temporal", "parietal", "occipital", "central"],
    )
    assert list(active_feats.keys()) == ["frontal", "temporal"]
    assert reports["parietal"]["skipped"] is True
    assert reports["occipital"]["skipped"] is True
    assert reports["central"]["skipped"] is True

    early_df = fuse_early(active_feats)
    assert early_df.shape[0] == 24
    assert muse_bundle.y is not None

    for mode in ("early", "late"):
        res = evaluate_fusion(
            region_features=active_feats,
            y=muse_bundle.y,
            groups=muse_bundle.groups,
            mode=mode,
            models=["logreg"],
            select_k_best=8,
        )
        assert res["active_regions"] == ["frontal", "temporal"]
        assert 0.0 <= res["models"]["logreg"]["balanced_accuracy"] <= 1.0
