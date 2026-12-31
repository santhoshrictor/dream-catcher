"""Leakage-free cross-validation runner for Team Astral Nova EEG pipelines.

Key guarantees:
- Imputers, scalers, optional feature selectors (``SelectKBest`` with
  ``mutual_info_classif``), and classifiers are always fit *inside* CV folds
  via ``sklearn.pipeline.Pipeline``.
- Uses ``LeaveOneGroupOut`` when ``n_groups <= 6``, else
  ``GroupKFold(n_splits=min(5, n_groups))``.
- Falls back to ``StratifiedKFold`` only when ``groups is None``, and
  explicitly flags the evaluation as non-grouped.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.core.dsp import clean_epochs
from src.core.io_adapters import DataBundle, make_synthetic_epochs_bundle
from src.regions import get_region_plugin


def build_classifier(model_name: str, random_state: int = 42) -> Any:
    """Instantiate a from-scratch scikit-learn classifier."""
    key = model_name.strip().lower()
    if key in {"logreg", "logistic_regression"}:
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)
    if key in {"rf", "random_forest"}:
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        )
    if key in {"hist_gbdt", "hgb", "hist_gradient_boosting"}:
        return HistGradientBoostingClassifier(random_state=random_state)
    raise ValueError(f"Unsupported model name: {model_name!r}")


def build_pipeline(
    model_name: str,
    n_features: int,
    use_feature_selection: bool = True,
    select_k_best: int | None = 12,
    random_state: int = 42,
) -> Pipeline:
    """Build a leakage-free sklearn Pipeline with inside-fold preprocessing and selection."""
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if use_feature_selection and select_k_best is not None and n_features > 1:
        k = max(1, min(int(select_k_best), n_features))
        score_fn = partial(mutual_info_classif, random_state=random_state)
        steps.append(("selector", SelectKBest(score_func=score_fn, k=k)))
    steps.append(("clf", build_classifier(model_name, random_state=random_state)))
    return Pipeline(steps=steps)


def resolve_cv_splitter(
    y: np.ndarray,
    groups: np.ndarray | None,
    loso_threshold: int = 6,
    max_group_splits: int = 5,
    random_state: int = 42,
) -> tuple[Any, str, bool]:
    """Select the appropriate CV splitter and flag whether it is grouped."""
    if groups is not None:
        unique_groups = np.unique(groups)
        n_groups = int(unique_groups.size)
        if n_groups < 2:
            raise ValueError(f"Need at least 2 groups for grouped CV, got {n_groups}.")
        if n_groups <= loso_threshold:
            return LeaveOneGroupOut(), f"LeaveOneGroupOut (n_groups={n_groups})", True
        n_splits = min(max_group_splits, n_groups)
        return GroupKFold(n_splits=n_splits), f"GroupKFold (n_splits={n_splits}, n_groups={n_groups})", True

    _, counts = np.unique(y, return_counts=True)
    n_splits = max(2, min(5, int(np.min(counts))))
    return (
        StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state),
        f"StratifiedKFold (NON-GROUPED, n_splits={n_splits})",
        False,
    )


def evaluate_models(
    X: pd.DataFrame | np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None = None,
    models: list[str] | None = None,
    use_feature_selection: bool = True,
    select_k_best: int | None = 12,
    loso_threshold: int = 6,
    max_group_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run leakage-free cross-validation across requested models."""
    X_arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    g_arr = np.asarray(groups) if groups is not None else None

    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {X_arr.shape}.")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("Number of samples in X and y must match.")
    if g_arr is not None and g_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("Number of samples in groups and y must match.")

    model_list = list(models or ["logreg", "random_forest", "hist_gbdt"])
    splitter, cv_name, is_grouped = resolve_cv_splitter(
        y_arr,
        g_arr,
        loso_threshold=loso_threshold,
        max_group_splits=max_group_splits,
        random_state=random_state,
    )

    labels = np.unique(y_arr)
    results: dict[str, Any] = {
        "cv_strategy": cv_name,
        "is_grouped": is_grouped,
        "n_samples": int(X_arr.shape[0]),
        "n_features": int(X_arr.shape[1]),
        "models": {},
    }

    for model_name in model_list:
        y_true_all: list[Any] = []
        y_pred_all: list[Any] = []
        fold_bal_accs: list[float] = []
        fold_f1s: list[float] = []
        per_group_scores: dict[str, dict[str, float]] = {}

        split_iter = splitter.split(X_arr, y_arr, g_arr) if is_grouped else splitter.split(X_arr, y_arr)
        for fold_idx, (train_idx, test_idx) in enumerate(split_iter):
            pipe = build_pipeline(
                model_name=model_name,
                n_features=X_arr.shape[1],
                use_feature_selection=use_feature_selection,
                select_k_best=select_k_best,
                random_state=random_state + fold_idx,
            )
            pipe.fit(X_arr[train_idx], y_arr[train_idx])
            preds = pipe.predict(X_arr[test_idx])

            y_true_fold = y_arr[test_idx]
            bal = float(balanced_accuracy_score(y_true_fold, preds))
            mf1 = float(f1_score(y_true_fold, preds, average="macro", zero_division=0))

            fold_bal_accs.append(bal)
            fold_f1s.append(mf1)
            y_true_all.extend(y_true_fold.tolist())
            y_pred_all.extend(preds.tolist())

            if is_grouped and g_arr is not None:
                for grp in np.unique(g_arr[test_idx]):
                    mask = g_arr[test_idx] == grp
                    g_bal = float(balanced_accuracy_score(y_true_fold[mask], preds[mask]))
                    g_f1 = float(f1_score(y_true_fold[mask], preds[mask], average="macro", zero_division=0))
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
            "pipeline_steps": [
                step_name
                for step_name, _ in build_pipeline(
                    model_name,
                    n_features=X_arr.shape[1],
                    use_feature_selection=use_feature_selection,
                    select_k_best=select_k_best,
                    random_state=random_state,
                ).steps
            ],
        }

    return results


def run_from_config(config_path: str | Path, bundle: DataBundle | None = None) -> dict[str, Any]:
    """Load YAML config, extract configured region features, and run CV evaluation."""
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg.get("data", {})
    if bundle is None:
        source = data_cfg.get("source", "synthetic")
        if source != "synthetic":
            raise ValueError(f"Direct CLI file loading not configured for source={source!r}.")
        syn = data_cfg.get("synthetic", {})
        bundle = make_synthetic_epochs_bundle(
            n_epochs=int(syn.get("n_epochs", 48)),
            n_channels=int(syn.get("n_channels", 8)),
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

    region_names = list(cfg.get("regions", ["frontal"]))
    feature_frames: list[pd.DataFrame] = []
    region_reports: dict[str, Any] = {}

    for rname in region_names:
        plugin = get_region_plugin(rname)
        extracted = plugin.extract(bundle)
        region_reports[rname] = extracted.info
        if extracted.skipped or extracted.features.empty:
            continue
        feature_frames.append(extracted.features)

    if not feature_frames:
        raise RuntimeError(f"No features extracted for configured regions: {region_names}")

    X = pd.concat(feature_frames, axis=1)
    if bundle.y is None:
        raise ValueError("Target labels 'y' are required to run cross-validation.")

    cv_cfg = cfg.get("cv", {})
    results = evaluate_models(
        X=X,
        y=bundle.y,
        groups=bundle.groups,
        models=cv_cfg.get("models", ["logreg", "random_forest", "hist_gbdt"]),
        use_feature_selection=bool(cv_cfg.get("use_feature_selection", True)),
        select_k_best=cv_cfg.get("select_k_best", 12),
        loso_threshold=int(cv_cfg.get("loso_threshold", 6)),
        max_group_splits=int(cv_cfg.get("max_group_splits", 5)),
        random_state=int(cv_cfg.get("random_state", 42)),
    )
    results["stage"] = cfg.get("stage", "unknown")
    results["regions"] = region_reports
    return results


def _format_results(results: dict[str, Any]) -> str:
    lines = [
        f"Stage: {results.get('stage', 'unknown')}",
        f"CV Strategy: {results['cv_strategy']} (grouped={results['is_grouped']})",
        f"Samples: {results['n_samples']} | Features: {results['n_features']}",
    ]
    for rname, info in results.get("regions", {}).items():
        status = "SKIPPED" if info.get("skipped") else "ACTIVE"
        lines.append(
            f"  Region [{rname}] -> {status} | matched={info.get('matched_channels', [])} | "
            f"pairs={info.get('asymmetry_pairs', [])}"
        )
    lines.append("Model Results:")
    for mname, metrics in results["models"].items():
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
    parser = argparse.ArgumentParser(description="Team Astral Nova leakage-free CV runner")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/01_frontal.yaml",
        help="Path to YAML stage configuration file.",
    )
    args = parser.parse_args()
    results = run_from_config(args.config)
    print(_format_results(results))


if __name__ == "__main__":
    main()
