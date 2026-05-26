"""Resolve output directories and load result files for the Streamlit UI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def list_run_directories(outputs_root: Path) -> list[Path]:
    if not outputs_root.exists():
        return []
    runs = sorted(outputs_root.glob("run_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return runs


def is_kfold_run(run_dir: Path) -> bool:
    return (run_dir / "kfold_cv_results.csv").exists() and any(run_dir.glob("fold_*"))


def list_folds(run_dir: Path) -> list[int]:
    folds = []
    for p in sorted(run_dir.glob("fold_*")):
        try:
            folds.append(int(p.name.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return folds


def resolve_results_dir(run_dir: Path, fold: int | None = None) -> Path:
    """
    For a standard run, returns run_dir.
    For k-fold, returns run_dir/fold_{n} when fold is set, else last fold.
    """
    if not is_kfold_run(run_dir):
        return run_dir
    folds = list_folds(run_dir)
    if not folds:
        return run_dir
    f = fold if fold is not None else folds[-1]
    sub = run_dir / f"fold_{f}"
    return sub if sub.exists() else run_dir


def load_optional_csv(path: Path) -> pd.DataFrame | None:
    """Load CSV if present and non-empty; return None for missing or blank files."""
    if not path.exists():
        return None
    if path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(path)
        if df.empty and len(df.columns) == 0:
            return None
        return df
    except pd.errors.EmptyDataError:
        return None


def _load_topsis_topk(results_dir: Path) -> pd.DataFrame | None:
    for pattern in ("fuzzy_topsis_top5_per_customer.csv", "fuzzy_topsis_top*_per_customer.csv"):
        matches = sorted(results_dir.glob(pattern))
        if matches:
            return load_optional_csv(matches[0])
    return None


def load_optional_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_compare_modes(run_dir: Path) -> list[str]:
    modes_dir = run_dir / "modes"
    if not modes_dir.is_dir():
        return []
    return sorted(p.name for p in modes_dir.iterdir() if p.is_dir())


def is_compare_all_run(run_dir: Path) -> bool:
    return (run_dir / "mode_comparison.csv").exists() and bool(list_compare_modes(run_dir))


def merge_mode_bundle(base: dict, mode_dir: Path) -> dict:
    """Overlay mode-specific DQN/training artifacts onto a root run bundle."""
    mode_bundle = load_result_bundle(mode_dir)
    merged = dict(base)
    for key in (
        "training_history",
        "training_trajectory",
        "dqn_results",
        "dqn_train",
        "dqn_test",
        "q_values",
    ):
        val = mode_bundle.get(key)
        if val is not None:
            merged[key] = val
    merged["mode_dir"] = mode_dir
    return merged


def load_compare_run_bundle(run_dir: Path, mode: str | None = None) -> dict:
    bundle = load_result_bundle(run_dir)
    modes = list_compare_modes(run_dir)
    if not modes:
        return bundle
    pick = mode if mode in modes else ("full_fusion" if "full_fusion" in modes else modes[0])
    return merge_mode_bundle(bundle, run_dir / "modes" / pick)


def load_result_bundle(results_dir: Path) -> dict:
    """Load all result artifacts from a results directory (single run or one fold)."""
    return {
        "dir": results_dir,
        "training_history": load_optional_csv(results_dir / "dqn_training_history.csv"),
        "training_trajectory": load_optional_csv(results_dir / "dqn_training_trajectory.csv"),
        "dqn_results": load_optional_csv(results_dir / "dqn_results.csv"),
        "dqn_train": load_optional_csv(results_dir / "dqn_train_results.csv"),
        "dqn_test": load_optional_csv(results_dir / "dqn_test_results.csv"),
        "q_values": load_optional_csv(results_dir / "dqn_q_values.csv"),
        "topsis": load_optional_csv(results_dir / "fuzzy_topsis_results.csv"),
        "topsis_best_customer": load_optional_csv(
            results_dir / "fuzzy_topsis_best_per_customer.csv"
        ),
        "topsis_top5_customer": _load_topsis_topk(results_dir),
        "topsis_best_step": load_optional_csv(results_dir / "fuzzy_topsis_best_per_step.csv"),
        "topsis_fpis_fnis": load_optional_csv(results_dir / "topsis_fpis_fnis.csv"),
        "far_rules": load_optional_csv(results_dir / "fuzzy_association_rules.csv"),
        "far_detail": load_optional_csv(results_dir / "fuzzy_association_rules_detail.csv"),
        "fuzzy_classes": load_optional_csv(results_dir / "adaptive_fuzzy_classes.csv"),
        "interactions": load_optional_csv(results_dir / "interactions_processed.csv"),
        "summary": load_optional_json(results_dir / "analysis_summary.json"),
        "mode_comparison": load_optional_csv(results_dir / "mode_comparison.csv"),
        "mode_comparison_meta": load_optional_json(results_dir / "mode_comparison.json"),
        "train_test_split": load_optional_json(results_dir / "train_test_split.json"),
        "topsis_fpis_json": load_optional_json(results_dir / "topsis_fpis_fnis.json"),
    }


def load_kfold_summary(run_dir: Path) -> pd.DataFrame | None:
    return load_optional_csv(run_dir / "kfold_cv_results.csv")


def load_kfold_mode_comparison(run_dir: Path) -> pd.DataFrame | None:
    df = load_optional_csv(run_dir / "kfold_mode_comparison.csv")
    if df is not None and "test_reward_mean_mean" in df.columns:
        df = df.copy()
        if "rank_test_reward" not in df.columns:
            df["rank_test_reward"] = (
                df["test_reward_mean_mean"].rank(ascending=False, method="min").astype(int)
            )
        if (
            "test_slate_hybrid_hit_rate_mean" in df.columns
            and "rank_test_hybrid" not in df.columns
        ):
            df["rank_test_hybrid"] = (
                df["test_slate_hybrid_hit_rate_mean"]
                .rank(ascending=False, method="min")
                .astype(int)
            )
        df = df.sort_values(
            ["test_reward_mean_mean", "test_slate_hybrid_hit_rate_mean"],
            ascending=[False, False],
            na_position="last",
        )
    return df


def load_kfold_mode_comparison_meta(run_dir: Path) -> dict | None:
    return load_optional_json(run_dir / "kfold_mode_comparison.json")


KFOLD_TEST_METRICS: list[tuple[str, str]] = [
    ("test_reward_mean", "Test reward (hybrid)"),
    ("test_topsis_top5_hit_rate", "TOPSIS top-5 hit rate"),
    ("test_slate_hybrid_hit_rate", "Hybrid hit rate"),
    ("test_topsis_alignment", "TOPSIS alignment"),
]


def kfold_metrics_for_ui() -> list[tuple[str, str]]:
    return list(KFOLD_TEST_METRICS)


def kfold_metric_label(metric: str) -> str:
    for key, label in KFOLD_TEST_METRICS:
        if key == metric:
            return label
    return metric.replace("_", " ")


def kfold_is_rate_metric(metric: str) -> bool:
    return metric != "test_reward_mean"


def load_kfold_fold_mode_details(run_dir: Path) -> pd.DataFrame | None:
    """Stack per-fold mode_comparison.csv files (compare-all K-fold runs)."""
    frames: list[pd.DataFrame] = []
    for fold_dir in sorted(run_dir.glob("fold_*")):
        mc_path = fold_dir / "mode_comparison.csv"
        if not mc_path.exists():
            continue
        df = load_optional_csv(mc_path)
        if df is None or df.empty:
            continue
        try:
            fold_num = int(fold_dir.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        part = df.copy()
        part["fold"] = fold_num
        frames.append(part)
    if frames:
        return pd.concat(frames, ignore_index=True)
    return None


def kfold_available_modes(fold_mode_df: pd.DataFrame | None) -> list[str]:
    if fold_mode_df is None or fold_mode_df.empty or "mode" not in fold_mode_df.columns:
        return []
    return sorted(fold_mode_df["mode"].unique().tolist())


def kfold_cv_df_for_mode(
    fold_mode_df: pd.DataFrame | None,
    cv_df: pd.DataFrame | None,
    mode: str,
) -> pd.DataFrame | None:
    """Per-fold rows for one integration mode."""
    if fold_mode_df is not None and not fold_mode_df.empty and "mode" in fold_mode_df.columns:
        sub = fold_mode_df[fold_mode_df["mode"] == mode].copy()
        if sub.empty:
            return None
        sub = sub.sort_values("fold")
        return sub

    if cv_df is None or cv_df.empty:
        return None
    d = cv_df[~cv_df["fold"].astype(str).str.upper().eq("MEAN")].copy()
    int_mode = d["integration_mode"].iloc[0] if "integration_mode" in d.columns and len(d) else mode
    if int_mode != mode and mode != "full_fusion":
        return None
    return d


def load_kfold_training_histories(
    run_dir: Path,
    mode: str,
) -> list[tuple[int, pd.DataFrame]]:
    """Load dqn_training_history.csv from each fold for the given integration mode."""
    out: list[tuple[int, pd.DataFrame]] = []
    for fold_num in list_folds(run_dir):
        candidates = [
            run_dir / f"fold_{fold_num}" / "modes" / mode / "dqn_training_history.csv",
            run_dir / f"fold_{fold_num}" / "dqn_training_history.csv",
        ]
        df = None
        for path in candidates:
            df = load_optional_csv(path)
            if df is not None and not df.empty:
                break
        if df is not None and not df.empty:
            if "episode" not in df.columns:
                df = df.copy()
                df["episode"] = range(1, len(df) + 1)
            out.append((fold_num, df))
    return out


def aggregate_kfold_training_histories(
    histories: list[tuple[int, pd.DataFrame]],
) -> pd.DataFrame | None:
    """Mean and std of training metrics by episode across folds."""
    if not histories:
        return None

    frames: list[pd.DataFrame] = []
    for fold_num, df in histories:
        part = df.copy()
        if "episode" not in part.columns:
            part["episode"] = range(1, len(part) + 1)
        part["fold"] = fold_num
        frames.append(part)

    stacked = pd.concat(frames, ignore_index=True)
    numeric_cols = [
        c
        for c in (
            "episode_reward",
            "train_eval_reward",
            "test_eval_reward",
            "loss",
            "epsilon",
        )
        if c in stacked.columns
    ]
    if not numeric_cols:
        return None

    rename_map = {
        "episode_reward": ("episode_reward_mean", "episode_reward_std"),
        "train_eval_reward": ("train_eval_mean", "train_eval_std"),
        "test_eval_reward": ("test_eval_mean", "test_eval_std"),
        "loss": ("loss_mean", "loss_std"),
        "epsilon": ("epsilon_mean", "epsilon_std"),
    }

    records: list[dict] = []
    for ep, grp in stacked.groupby("episode"):
        row: dict = {"episode": int(ep)}
        for col in numeric_cols:
            mean_name, std_name = rename_map.get(col, (f"{col}_mean", f"{col}_std"))
            vals = pd.to_numeric(grp[col], errors="coerce")
            row[mean_name] = float(vals.mean()) if vals.notna().any() else float("nan")
            row[std_name] = float(vals.std(ddof=0)) if len(vals) > 1 else 0.0
        records.append(row)

    result = pd.DataFrame(records).sort_values("episode")
    return result if not result.empty else None
