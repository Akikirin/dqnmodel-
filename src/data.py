"""Load Metaverse CSV / DataFrame with train-only normalization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    ALL_OUTCOME_FEATURES,
    CSV_COLUMN_MAP,
    FAR_CONSEQUENT_FEATURE,
    NON_NEGATIVE_COLUMNS,
    REWARD_CRITERIA,
    STATE_FEATURES,
    TOPSIS_CRITERIA,
)


def state_vector(row: pd.Series, features: list[str] | None = None) -> np.ndarray:
    """Build DQN state array from a states_df row."""
    cols = features or STATE_FEATURES
    return np.array([float(row[c]) for c in cols], dtype=np.float32)


def criteria_vector(row: pd.Series, criteria: list[str] | None = None) -> np.ndarray:
    """Build reward-criteria array from an outcomes row."""
    cols = criteria or REWARD_CRITERIA
    return np.array([float(row[c]) for c in cols], dtype=np.float32)


def _clip_non_negative(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Set any value below 0 to 0 (e.g. avatar_interaction_time can be negative in raw data)."""
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = out[col].astype(float).clip(lower=0)
    return out


def _encode_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    customers = sorted(df["customer_id"].unique())
    products = sorted(df["product_id"].unique())
    cust_map = {c: i for i, c in enumerate(customers)}
    prod_map = {p: i for i, p in enumerate(products)}
    out = df.copy()
    out["customer_id_raw"] = out["customer_id"]
    out["product_id_raw"] = out["product_id"]
    out["customer_id"] = out["customer_id"].map(cust_map)
    out["product_id"] = out["product_id"].map(prod_map)
    return out, cust_map, prod_map


def _normalize_columns(
    raw: pd.DataFrame,
    columns: list[str],
    stats: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    out = raw.copy()
    norm_stats = stats or {}
    for col in columns:
        vals = out[col].astype(float).clip(lower=0)
        if col not in norm_stats:
            lo, hi = float(vals.min()), float(vals.max())
            norm_stats[col] = {"min": float(lo), "max": float(hi)}
        lo = norm_stats[col]["min"]
        hi = norm_stats[col]["max"]
        out[col] = (vals - lo) / (hi - lo) if hi - lo > 1e-12 else 0.5
    return out, norm_stats


def prepare_metaverse_frames(
    raw: pd.DataFrame,
    norm_stats: dict | None = None,
    norm_fit_mask: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    raw = raw.rename(columns=CSV_COLUMN_MAP)
    required = ["customer_id", "product_id"] + STATE_FEATURES + ALL_OUTCOME_FEATURES
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns after mapping: {missing}")

    # Clip negatives on raw-scale columns before normalization
    clip_cols = [c for c in NON_NEGATIVE_COLUMNS if c in raw.columns]
    raw = _clip_non_negative(raw, clip_cols)

    raw, cust_map, prod_map = _encode_ids(raw)
    norm_cols = list(dict.fromkeys(STATE_FEATURES + ALL_OUTCOME_FEATURES))

    if norm_fit_mask is not None:
        fit_df = raw.loc[norm_fit_mask, norm_cols]
        fit_stats = {}
        for col in norm_cols:
            vals = fit_df[col].astype(float).clip(lower=0)
            fit_stats[col] = {"min": float(vals.min()), "max": float(vals.max())}
        raw, norm_stats = _normalize_columns(raw, norm_cols, fit_stats)
    else:
        raw, norm_stats = _normalize_columns(raw, norm_cols, norm_stats)

    raw = raw.sort_values(["customer_id", "product_id_raw"])
    raw["step"] = raw.groupby("customer_id").cumcount()

    states_df = (
        raw[["customer_id", "step"] + STATE_FEATURES]
        .drop_duplicates(subset=["customer_id", "step"])
        .reset_index(drop=True)
    )
    topsis_cols = [c for c in TOPSIS_CRITERIA if c in raw.columns]
    outcome_cols = list(dict.fromkeys(topsis_cols))
    # FAR consequent needed on outcomes even when not a TOPSIS criterion
    if FAR_CONSEQUENT_FEATURE in raw.columns and FAR_CONSEQUENT_FEATURE not in outcome_cols:
        outcome_cols.append(FAR_CONSEQUENT_FEATURE)
    outcomes_df = (
        raw[["customer_id", "product_id"] + outcome_cols]
        .drop_duplicates(subset=["customer_id", "product_id"])
        .reset_index(drop=True)
    )
    interaction_cols = (
        ["customer_id", "product_id", "step"]
        + STATE_FEATURES
        + [c for c in ALL_OUTCOME_FEATURES if c in raw.columns]
    )
    interactions_df = raw[interaction_cols].copy()

    catalog = (
        raw.groupby("product_id", as_index=False)
        .agg(
            product_code=("product_id_raw", "first"),
            mean_purchase=("purchase_intention", "mean"),
            mean_complexity=("operational_complexity", "mean"),
        )
        .sort_values("product_id")
    )

    meta = {
        "n_customers": int(raw["customer_id"].nunique()),
        "n_products": int(raw["product_id"].nunique()),
        "n_rows": int(len(raw)),
        "customer_map": cust_map,
        "product_map": prod_map,
        "norm_stats": norm_stats,
        "negative_values_clipped": True,
    }
    return states_df, outcomes_df, catalog, interactions_df, meta


def load_metaverse_csv(path: Path, **kwargs) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    raw = pd.read_csv(path)
    meta_extra = {"source": str(path)}
    frames = prepare_metaverse_frames(raw, **kwargs)
    frames[4].update(meta_extra)
    return frames


def split_customer_ids(
    customer_ids: list | np.ndarray,
    train_pct: float,
    test_pct: float,
    seed: int = 42,
) -> tuple[list, list]:
    """Shuffle encoded customer ids into train / test sets."""
    ids = sorted({int(c) for c in customer_ids})
    n = len(ids)
    if n < 2:
        return ids, ids

    rng = np.random.default_rng(seed)
    shuffled = np.array(ids)
    rng.shuffle(shuffled)

    total = train_pct + test_pct
    test_frac = test_pct / total if total > 0 else 0.2
    n_test = max(1, int(round(n * test_frac)))
    n_test = min(n_test, n - 1)

    test_ids = shuffled[:n_test].tolist()
    train_ids = shuffled[n_test:].tolist()
    return train_ids, test_ids


def filter_frames_by_customers(
    states_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    interactions_df: pd.DataFrame | None,
    customer_ids: list | np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Keep rows for the given encoded customer ids."""
    cid_set = {int(c) for c in customer_ids}
    s = states_df[states_df["customer_id"].isin(cid_set)].copy()
    o = outcomes_df[outcomes_df["customer_id"].isin(cid_set)].copy()
    if interactions_df is None:
        return s, o, None
    i = interactions_df[interactions_df["customer_id"].isin(cid_set)].copy()
    return s, o, i


def subset_feature_columns(
    states_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    state_features: list[str],
    reward_criteria: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Restrict frames to selected state / reward columns."""
    state_cols = ["customer_id", "step"] + [c for c in state_features if c in states_df.columns]
    out_reward = list(dict.fromkeys(reward_criteria))
    if FAR_CONSEQUENT_FEATURE in outcomes_df.columns and FAR_CONSEQUENT_FEATURE not in out_reward:
        out_reward.append(FAR_CONSEQUENT_FEATURE)
    out_cols = ["customer_id", "product_id"] + [c for c in out_reward if c in outcomes_df.columns]
    inter_extra = (
        [FAR_CONSEQUENT_FEATURE]
        if FAR_CONSEQUENT_FEATURE in interactions_df.columns
        and FAR_CONSEQUENT_FEATURE not in reward_criteria
        else []
    )
    inter_cols = list(
        dict.fromkeys(
            ["customer_id", "product_id", "step"]
            + [c for c in state_features if c in interactions_df.columns]
            + [c for c in reward_criteria if c in interactions_df.columns]
            + inter_extra
        )
    )
    s = states_df[state_cols].copy()
    o = outcomes_df[out_cols].copy()
    i = interactions_df[inter_cols].copy()
    return s, o, i


def load_with_train_test_split(
    raw: pd.DataFrame,
    train_pct: float,
    test_pct: float,
    seed: int = 42,
    train_customers_raw: list | None = None,
    test_customers_raw: list | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, list[int], list[int]]:
    """
    Prepare frames with normalization fit on train customers only.
    Returns encoded train/test customer id lists.
    """
    mapped = raw.rename(columns=CSV_COLUMN_MAP)
    if "customer_id" not in mapped.columns:
        raise ValueError("customer_id column required")

    all_raw = sorted(mapped["customer_id"].unique().tolist())
    if train_customers_raw is None or test_customers_raw is None:
        rng = np.random.default_rng(seed)
        shuffled = np.array(all_raw)
        rng.shuffle(shuffled)
        total = train_pct + test_pct
        test_frac = test_pct / total if total > 0 else 0.2
        n_test = max(1, int(round(len(shuffled) * test_frac)))
        n_test = min(n_test, len(shuffled) - 1)
        test_customers_raw = shuffled[:n_test].tolist()
        train_customers_raw = shuffled[n_test:].tolist()

    train_set = set(train_customers_raw)
    norm_fit_mask = mapped["customer_id"].isin(train_set)

    states_df, outcomes_df, catalog, interactions_df, meta = prepare_metaverse_frames(
        raw, norm_fit_mask=norm_fit_mask
    )

    cust_map = meta["customer_map"]
    train_ids = [int(cust_map[c]) for c in train_customers_raw if c in cust_map]
    test_ids = [int(cust_map[c]) for c in test_customers_raw if c in cust_map]
    meta["train_customer_ids"] = train_ids
    meta["test_customer_ids"] = test_ids
    return states_df, outcomes_df, catalog, interactions_df, meta, train_ids, test_ids


def load_dataset(cfg) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load CSV from TrainConfig and build all frames."""
    from .config import TrainConfig

    if not isinstance(cfg, TrainConfig):
        raise TypeError("cfg must be TrainConfig")
    return load_metaverse_csv(cfg.resolved_data_path())


def save_metaverse_artifacts(
    out_dir: Path,
    states_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    catalog: pd.DataFrame,
    meta: dict,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    states_df.to_csv(out_dir / "states.csv", index=False)
    outcomes_df.to_csv(out_dir / "outcomes.csv", index=False)
    catalog.to_csv(out_dir / "product_catalog.csv", index=False)
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
