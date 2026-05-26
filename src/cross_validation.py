"""Customer-level train/test split and K-fold cross-validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .config import INTEGRATION_MODE_LABELS, TrainConfig
from .data import load_with_train_test_split


def split_customers(customer_ids, train_pct, test_pct, seed=42):
    from .data import split_customer_ids

    return split_customer_ids(customer_ids, train_pct, test_pct, seed)


def kfold_raw_customer_splits(
    raw_customer_ids: list,
    n_folds: int = 5,
    seed: int = 42,
) -> list[tuple[list, list]]:
    ids = np.array(sorted(set(raw_customer_ids)))
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [(ids[tr].tolist(), ids[te].tolist()) for tr, te in kf.split(ids)]


def _fold_row_from_summary(fold_i: int, train_ids: list, test_ids: list, summary: dict) -> dict:
    return {
        "fold": fold_i + 1,
        "n_train_customers": len(train_ids),
        "n_test_customers": len(test_ids),
        "train_reward_mean": summary.get("train_reward_mean"),
        "test_reward_mean": summary.get("test_reward_mean"),
        "test_topsis_alignment": summary.get("test_topsis_alignment"),
        "test_topsis_top5_hit_rate": summary.get("test_topsis_top5_hit_rate"),
        "test_slate_hybrid_hit_rate": summary.get("test_slate_hybrid_hit_rate"),
        "integration_mode": summary.get("integration_mode"),
        "n_fuzzy_rules": summary.get("n_fuzzy_rules"),
    }


def _fold_row_from_mode_comp(
    fold_i: int,
    train_ids: list,
    test_ids: list,
    mode_comp: pd.DataFrame,
    mode: str = "full_fusion",
) -> dict:
    sub = mode_comp[mode_comp["mode"] == mode]
    if sub.empty:
        sub = mode_comp.iloc[[0]]
    row = sub.iloc[0]
    return {
        "fold": fold_i + 1,
        "n_train_customers": len(train_ids),
        "n_test_customers": len(test_ids),
        "train_reward_mean": row.get("train_reward_mean"),
        "test_reward_mean": row.get("test_reward_mean"),
        "test_topsis_alignment": row.get("test_topsis_alignment"),
        "test_topsis_top5_hit_rate": row.get("test_topsis_top5_hit_rate"),
        "test_slate_hybrid_hit_rate": row.get("test_slate_hybrid_hit_rate"),
        "integration_mode": mode,
        "n_fuzzy_rules": None,
    }


def _append_mean_row(cv_df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "n_train_customers",
        "n_test_customers",
        "train_reward_mean",
        "test_reward_mean",
        "test_topsis_alignment",
        "test_topsis_top5_hit_rate",
        "test_slate_hybrid_hit_rate",
        "n_fuzzy_rules",
    ]
    summary_row: dict = {"fold": "MEAN"}
    for col in numeric_cols:
        if col in cv_df.columns:
            summary_row[col] = pd.to_numeric(cv_df[col], errors="coerce").mean()
    if "integration_mode" in cv_df.columns:
        summary_row["integration_mode"] = cv_df["integration_mode"].iloc[0]
    return pd.concat([cv_df, pd.DataFrame([summary_row])], ignore_index=True)


def _aggregate_mode_comparison_across_folds(mode_frames: list[pd.DataFrame]) -> pd.DataFrame:
    stacked = pd.concat(mode_frames, ignore_index=True)
    metric_cols = [
        "train_reward_mean",
        "test_reward_mean",
        "test_topsis_top5_hit_rate",
        "test_topsis_alignment",
        "test_slate_hybrid_hit_rate",
    ]
    rows: list[dict] = []
    for mode, grp in stacked.groupby("mode"):
        row: dict = {
            "mode": mode,
            "mode_label": INTEGRATION_MODE_LABELS.get(mode, mode),
            "n_folds": len(grp),
        }
        for col in metric_cols:
            if col not in grp.columns:
                continue
            vals = pd.to_numeric(grp[col], errors="coerce")
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_std"] = float(vals.std(ddof=0)) if len(vals) > 1 else 0.0
        rows.append(row)

    agg_df = pd.DataFrame(rows)
    if not agg_df.empty and "test_reward_mean_mean" in agg_df.columns:
        agg_df = agg_df.sort_values(
            ["test_reward_mean_mean", "test_slate_hybrid_hit_rate_mean"],
            ascending=[False, False],
        )
        agg_df["rank_test_reward"] = (
            agg_df["test_reward_mean_mean"]
            .rank(ascending=False, method="min")
            .astype(int)
        )
    if not agg_df.empty and "test_slate_hybrid_hit_rate_mean" in agg_df.columns:
        agg_df["rank_test_hybrid"] = (
            agg_df["test_slate_hybrid_hit_rate_mean"]
            .rank(ascending=False, method="min")
            .astype(int)
        )
    if not agg_df.empty and "test_topsis_top5_hit_rate_mean" in agg_df.columns:
        agg_df["rank_test_top5"] = (
            agg_df["test_topsis_top5_hit_rate_mean"]
            .rank(ascending=False, method="min")
            .astype(int)
        )
    return agg_df


def run_kfold_cv(
    raw_df: pd.DataFrame,
    cfg: TrainConfig,
    out_dir: Path,
    progress_callback=None,
) -> pd.DataFrame:
    """K-fold CV on raw customer IDs; each fold re-normalizes on train customers only."""
    from .analysis_core import (
        _prepare_analysis_context,
        run_all_modes_comparison,
        run_full_analysis_on_frames,
    )

    folds = kfold_raw_customer_splits(raw_df["customer_id"].unique(), cfg.n_folds, cfg.seed)
    rows: list[dict] = []
    mode_frames: list[pd.DataFrame] = []

    for fold_i, (train_raw, test_raw) in enumerate(folds):
        fold_dir = out_dir / f"fold_{fold_i + 1}"
        if progress_callback:
            progress_callback(f"Fold {fold_i + 1}/{cfg.n_folds}: preparing data...")

        states_df, outcomes_df, catalog, interactions_df, meta, train_ids, test_ids = (
            load_with_train_test_split(
                raw_df,
                cfg.train_pct,
                cfg.test_pct,
                cfg.seed,
                train_customers_raw=train_raw,
                test_customers_raw=test_raw,
            )
        )

        if cfg.compare_all_modes:
            if progress_callback:
                progress_callback(
                    f"Fold {fold_i + 1}/{cfg.n_folds}: compare all integration modes..."
                )
            ctx = _prepare_analysis_context(
                cfg=cfg,
                states_df=states_df,
                outcomes_df=outcomes_df,
                catalog=catalog,
                interactions_df=interactions_df,
                meta=meta,
                out_dir=fold_dir,
                train_customer_ids=train_ids,
                test_customer_ids=test_ids,
                state_features=cfg.state_features,
                reward_criteria=cfg.reward_criteria,
                progress_callback=progress_callback,
            )
            run_all_modes_comparison(cfg, ctx, fold_dir, progress_callback=progress_callback)
            mode_comp = pd.read_csv(fold_dir / "mode_comparison.csv")
            mode_comp["fold"] = fold_i + 1
            mode_frames.append(mode_comp)
            rows.append(_fold_row_from_mode_comp(fold_i, train_ids, test_ids, mode_comp))
        else:
            if progress_callback:
                progress_callback(f"Fold {fold_i + 1}/{cfg.n_folds}: training DQN...")
            summary = run_full_analysis_on_frames(
                cfg=cfg,
                states_df=states_df,
                outcomes_df=outcomes_df,
                catalog=catalog,
                interactions_df=interactions_df,
                meta=meta,
                out_dir=fold_dir,
                train_customer_ids=train_ids,
                test_customer_ids=test_ids,
                state_features=cfg.state_features,
                reward_criteria=cfg.reward_criteria,
                progress_callback=progress_callback,
            )
            rows.append(_fold_row_from_summary(fold_i, train_ids, test_ids, summary))

    cv_df = pd.DataFrame(rows)
    cv_df = _append_mean_row(cv_df)
    cv_df.to_csv(out_dir / "kfold_cv_results.csv", index=False)

    meta = {
        "n_folds": cfg.n_folds,
        "compare_all_modes": cfg.compare_all_modes,
        "integration_mode": cfg.integration_mode if not cfg.compare_all_modes else "full_fusion",
        "seed": cfg.seed,
    }
    with open(out_dir / "kfold_cv_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if cfg.compare_all_modes and mode_frames:
        agg_df = _aggregate_mode_comparison_across_folds(mode_frames)
        agg_df.to_csv(out_dir / "kfold_mode_comparison.csv", index=False)
        with open(out_dir / "kfold_mode_comparison.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n_folds": cfg.n_folds,
                    "rows": json.loads(agg_df.to_json(orient="records")),
                    "ranking_note": "Primary: test_reward_mean_mean; tie-break: test_slate_hybrid_hit_rate_mean",
                },
                f,
                indent=2,
            )

    return cv_df
