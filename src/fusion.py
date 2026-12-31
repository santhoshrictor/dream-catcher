"""Leakage-free multi-region fusion for Team Astral Nova EEG pipelines.

Supported fusion modes (evaluated under identical GroupKFold / LeaveOneGroupOut splits):
- **Early fusion:** Concatenate available region feature matrices inside each fold
  before ``SimpleImputer`` -> ``StandardScaler`` -> optional ``SelectKBest`` -> classifier.
- **Late fusion (probability voting):** Train a separate in-fold pipeline per
  available region and average their ``predict_proba`` outputs (weighted or uniform),
  falling back cleanly to available regions if any region is skipped.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from src.core.cv_runner import build_pipeline, resolve_cv_splitter
from src.core.dsp import clean_epochs
from src.core.io_adapters import DataBundle, make_synthetic_epochs_bundle
from src.regions import get_region_plugin


def _filter_active_regions(region_features: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Return only non-empty region feature DataFrames."""
    active: dict[str, pd.DataFrame] = {}
    for name, df in region_features.items():
        if df is not None and not df.empty and df.shape[1] > 0:
            active[name] = df
    if not active:
        raise ValueError("No active non-empty region feature matrices available for fusion.")
    return active


def fuse_early(region_features: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Concatenate available region feature matrices column-wise."""
    active = _filter_active_regions(region_features)
    return pd.concat(list(active.values()), axis=1)


def fuse_late_proba(
    region_probabilities: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Average predicted class probability matrices across available regions."""
    if not region_probabilities:
        raise ValueError("region_probabilities must contain at least one region.")

    names = list(region_probabilities.keys())
    if weights is None:
        raw_w = np.ones(len(names), dtype=float)
    else:
        raw_w = np.array([float(weights.get(n, 0.0)) for n in names], dtype=float)
        if np.sum(raw_w) <= 0.0:
            raw_w = np.ones(len(names), dtype=float)

    norm_w = raw_w / np.sum(raw_w)
    blended = np.zeros_like(np.asarray(region_probabilities[names[0]], dtype=float))
    for w, name in zip(norm_w, names):
        blended += w * np.asarray(region_probabilities[name], dtype=float)
    return blended


def extract_region_features(
    bundle: DataBundle,
    region_names: list[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Extract feature DataFrames per region, cleanly skipping missing regions."""
    active_features: dict[str, pd.DataFrame] = {}
    region_reports: dict[str, Any] = {}

    for rname in region_names:
        plugin = get_region_plugin(rname)
        extracted = plugin.extract(bundle)
        region_reports[rname] = extracted.info
        if not extracted.skipped and not extracted.features.empty:
            active_features[rname] = extracted.features

    return active_features, region_reports


def evaluate_fusion(
    region_features: dict[str, pd.DataFrame],
    y: np.ndarray,
    groups: np.ndarray | None = None,
    mode: str = "early",
    models: list[str] | None = None,
    use_feature_selection: bool = True,
    select_k_best: int | None = 12,
    loso_threshold: int = 6,
    max_group_splits: int = 5,
    weights: dict[str, float] | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate early or late fusion strictly inside grouped CV folds."""
    mode_key = mode.strip().lower()
    if mode_key not in {"early", "late"}:
        raise ValueError(f"Unsupported fusion mode {mode!r}; expected 'early' or 'late'.")

    active = _filter_active_regions(region_features)
    y_arr = np.asarray(y)
    g_arr = np.asarray(groups) if groups is not None else None
    labels = np.unique(y_arr)
    model_list = list(models or ["logreg", "random_forest", "hist_gbdt"])

    splitter, cv_name, is_grouped = resolve_cv_splitter(
        y_arr,
        g_arr,
        loso_threshold=loso_threshold,
        max_group_splits=max_group_splits,
        random_state=random_state,
    )

    # Pre-extract numpy arrays per region so slicing happens cleanly inside each fold.
    region_arrays = {name: df.to_numpy(dtype=float) for name, df in active.items()}
    n_samples = y_arr.shape[0]
    total_features = int(sum(arr.shape[1] for arr in region_arrays.values()))

    results: dict[str, Any] = {
        "fusion_mode": mode_key,
        "active_regions": list(active.keys()),
        "cv_strategy": cv_name,
        "is_grouped": is_grouped,
        "n_samples": int(n_samples),
        "n_features": total_features,
        "models": {},
    }

    for model_name in model_list:
        y_true_all: list[Any] = []
        y_pred_all: list[Any] = []
        fold_bal_accs: list[float] = []
        fold_f1s: list[float] = []
        per_group_scores: dict[str, dict[str, float]] = {}

        dummy_X = np.zeros((n_samples, 1), dtype=float)
        split_iter = splitter.split(dummy_X, y_arr, g_arr) if is_grouped else splitter.split(dummy_X, y_arr)

        for fold_idx, (train_idx, test_idx) in enumerate(split_iter):
            y_train = y_arr[train_idx]
            y_test = y_arr[test_idx]

            if mode_key == "early":
                X_train = np.hstack([region_arrays[r][train_idx] for r in active.keys()])
                X_test = np.hstack([region_arrays[r][test_idx] for r in active.keys()])
                pipe = build_pipeline(
                    model_name=model_name,
                    n_features=X_train.shape[1],
                    use_feature_selection=use_feature_selection,
                    select_k_best=select_k_best,
                    random_state=random_state + fold_idx,
                )
                pipe.fit(X_train, y_train)
                preds = pipe.predict(X_test)
            else:
                region_probas: dict[str, np.ndarray] = {}
                for r_idx, rname in enumerate(active.keys()):
                    X_r_train = region_arrays[rname][train_idx]
                    X_r_test = region_arrays[rname][test_idx]
                    pipe = build_pipeline(
                        model_name=model_name,
                        n_features=X_r_train.shape[1],
                        use_feature_selection=use_feature_selection,
                        select_k_best=select_k_best,
                        random_state=random_state + fold_idx * 10 + r_idx,
                    )
                    pipe.fit(X_r_train, y_train)
                    probs = pipe.predict_proba(X_r_test)
                    clf_classes = pipe.named_steps["clf"].classes_
                    if probs.shape[1] != labels.size or not np.array_equal(clf_classes, labels):
                        aligned = np.zeros((X_r_test.shape[0], labels.size), dtype=float)
                        for col_i, cls in enumerate(clf_classes):
                            target_i = int(np.where(labels == cls)[0][0])
                            aligned[:, target_i] = probs[:, col_i]
                        probs = aligned
                    region_probas[rname] = probs

                avg_proba = fuse_late_proba(region_probas, weights=weights)
                preds = labels[np.argmax(avg_proba, axis=1)]

            bal = float(balanced_accuracy_score(y_test, preds))
            mf1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
            fold_bal_accs.append(bal)
            fold_f1s.append(mf1)
            y_true_all.extend(y_test.tolist())
            y_pred_all.extend(preds.tolist())

            if is_grouped and g_arr is not None:
                for grp in np.unique(g_arr[test_idx]):
                    mask = g_arr[test_idx] == grp
                    g_bal = float(balanced_accuracy_score(y_test[mask], preds[mask]))
                    g_f1 = float(f1_score(y_test[mask], preds[mask], average="macro", zero_division=0))
                    per_group_scores[str(grp)] = {"balanced_accuracy": g_bal, "macro_f1": g_f1}

        overall_bal = float(balanced_accuracy_score(y_true_all, y_pred_all))
        overall_f1 = float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0))
        cm = confusion_matrix(y_true_all, y_pred_all, labels=labels).tolist()

        if per_group_scores:
            subj_bals = [v["balanced_accuracy"] for v in per_group_scores.values()]
            subj_f1s = [v["macro_f1"] for v in per_group_scores.values()]
        else:
            subj_bals = fold_bal_accs
            subj_f1s = fold_f1s

        results["models"][model_name] = {
            "balanced_accuracy": overall_bal,
            "macro_f1": overall_f1,
            "confusion_matrix": cm,
            "labels": labels.tolist(),
            "per_subject": per_group_scores,
            "per_subject_balanced_accuracy_mean": float(np.mean(subj_bals)),
            "per_subject_balanced_accuracy_std": float(np.std(subj_bals)),
            "per_subject_macro_f1_mean": float(np.mean(subj_f1s)),
            "per_subject_macro_f1_std": float(np.std(subj_f1s)),
        }

    return results


def run_fusion_from_config(
    config_path: str | Path,
    bundle: DataBundle | None = None,
    mode: str = "both",
) -> dict[str, Any]:
    """Load config, extract active regions, and evaluate early and/or late fusion."""
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    if bundle is None:
        syn = data_cfg.get("synthetic", {})
        bundle = make_synthetic_epochs_bundle(
            n_epochs=int(syn.get("n_epochs", 48)),
            n_channels=int(syn.get("n_channels", 17)),
            n_times=int(syn.get("n_times", 300)),
            sfreq=float(syn.get("sfreq", 150.0)),
            n_subjects=int(syn.get("n_subjects", 6)),
            n_classes=int(syn.get("n_classes", 2)),
            ch_names=syn.get("ch_names"),
            random_state=int(syn.get("random_state", 42)),
        )

    dsp_cfg = cfg.get("dsp", {})
    if bundle.mode == "epochs" and bundle.X_epochs is not None and bundle.sfreq is not None:
        cleaned = clean_epochs(
            bundle.X_epochs,
            fs=bundle.sfreq,
            l_freq=dsp_cfg.get("l_freq", 1.0),
            h_freq=dsp_cfg.get("h_freq", 45.0),
            notch_freq=dsp_cfg.get("notch_freq", 50.0),
            notch_q=float(dsp_cfg.get("notch_q", 30.0)),
            filter_order=int(dsp_cfg.get("filter_order", 4)),
        )
        bundle = DataBundle(
            mode="epochs",
            X_epochs=cleaned,
            ch_names=bundle.ch_names,
            sfreq=bundle.sfreq,
            y=bundle.y,
            groups=bundle.groups,
            metadata=dict(bundle.metadata),
        )

    if bundle.y is None:
        raise ValueError("Target labels 'y' are required for fusion evaluation.")

    region_names = list(cfg.get("regions", ["frontal", "temporal", "parietal", "occipital", "central"]))
    active_features, region_reports = extract_region_features(bundle, region_names)

    cv_cfg = cfg.get("cv", {})
    modes_to_run = ["early", "late"] if mode == "both" else [mode]
    out: dict[str, Any] = {
        "stage": cfg.get("stage", "unknown"),
        "regions": region_reports,
        "active_regions": list(active_features.keys()),
        "fusion_results": {},
    }
    for m in modes_to_run:
        out["fusion_results"][m] = evaluate_fusion(
            region_features=active_features,
            y=bundle.y,
            groups=bundle.groups,
            mode=m,
            models=cv_cfg.get("models", ["logreg", "random_forest", "hist_gbdt"]),
            use_feature_selection=bool(cv_cfg.get("use_feature_selection", True)),
            select_k_best=cv_cfg.get("select_k_best", 12),
            loso_threshold=int(cv_cfg.get("loso_threshold", 6)),
            max_group_splits=int(cv_cfg.get("max_group_splits", 5)),
            random_state=int(cv_cfg.get("random_state", 42)),
        )
    return out


def _format_fusion_output(report: dict[str, Any]) -> str:
    lines = [
        f"Stage: {report['stage']} | Active Regions: {report['active_regions']}",
    ]
    for rname, info in report["regions"].items():
        status = "SKIPPED" if info.get("skipped") else "ACTIVE"
        lines.append(
            f"  Region [{rname}] -> {status} | matched={info.get('matched_channels', [])} | "
            f"pairs={info.get('asymmetry_pairs', [])}"
        )
    for mode_name, res in report["fusion_results"].items():
        lines.append(
            f"Fusion Mode: {mode_name.upper()} | CV: {res['cv_strategy']} | "
            f"Samples: {res['n_samples']} | Features: {res['n_features']}"
        )
        for mname, metrics in res["models"].items():
            lines.append(
                f"  - {mname:15s} | bal_acc={metrics['balanced_accuracy']:.4f} | "
                f"macro_f1={metrics['macro_f1']:.4f} | "
                f"subj_bal_acc={metrics['per_subject_balanced_accuracy_mean']:.4f} "
                f"+/- {metrics['per_subject_balanced_accuracy_std']:.4f} | "
                f"subj_f1={metrics['per_subject_macro_f1_mean']:.4f} "
                f"+/- {metrics['per_subject_macro_f1_std']:.4f}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Team Astral Nova multi-region fusion runner")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/05_all_regions.yaml",
        help="Path to YAML stage configuration file.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["early", "late", "both"],
        default="both",
        help="Fusion strategy to evaluate.",
    )
    args = parser.parse_args()
    report = run_fusion_from_config(args.config, mode=args.mode)
    print(_format_fusion_output(report))


if __name__ == "__main__":
    main()
