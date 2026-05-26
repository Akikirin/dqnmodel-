"""Slate recommendation rewards (hybrid purchase-intention + TOPSIS)."""

from __future__ import annotations

import numpy as np

from .config import FAR_CONSEQUENT_COL, SLATE_REWARD_MODES


def build_purchase_intention_lookup(outcomes_df) -> dict[tuple[int, int], float]:
    if outcomes_df is None or FAR_CONSEQUENT_COL not in outcomes_df.columns:
        return {}
    lookup: dict[tuple[int, int], float] = {}
    for _, row in outcomes_df.iterrows():
        key = (int(row["customer_id"]), int(row["product_id"]))
        lookup[key] = float(row[FAR_CONSEQUENT_COL])
    return lookup


def compute_slate_reward(
    customer_id: int,
    slate: list[int],
    topsis_lookup: dict[tuple[int, int], float],
    pi_lookup: dict[tuple[int, int], float],
    *,
    slate_reward_mode: str = "hybrid",
    pi_threshold: float = 0.66,
) -> tuple[float, dict]:
    """
    Hybrid (paper): max TOPSIS score among slate products with purchase_intention >= threshold.
    binary_h: 1.0 if any high-PI product in slate else 0.
    topsis_mean: mean TOPSIS over slate (baseline ablation).
    """
    slate = list(dict.fromkeys(int(p) for p in slate))
    cid = int(customer_id)
    mode = slate_reward_mode if slate_reward_mode in SLATE_REWARD_MODES else "hybrid"

    topsis_scores = []
    high_pi_hits: list[tuple[int, float]] = []
    for pid in slate:
        key = (cid, pid)
        ts = float(topsis_lookup.get(key, 0.0))
        pi = float(pi_lookup.get(key, 0.0))
        topsis_scores.append(ts)
        if pi >= pi_threshold:
            high_pi_hits.append((pid, ts))

    info = {
        "slate_reward_mode": mode,
        "slate_hybrid_hit": False,
        "reward_product_id": None,
        "n_high_pi_in_slate": len(high_pi_hits),
    }

    if mode == "binary_h":
        hit = len(high_pi_hits) > 0
        info["slate_hybrid_hit"] = hit
        if hit:
            info["reward_product_id"] = int(high_pi_hits[0][0])
        return (1.0 if hit else 0.0), info

    if mode == "topsis_mean":
        if not topsis_scores:
            return 0.0, info
        return float(np.mean(topsis_scores)), info

    # hybrid
    if not high_pi_hits:
        return 0.0, info
    best_pid, best_ts = max(high_pi_hits, key=lambda x: x[1])
    info["slate_hybrid_hit"] = True
    info["reward_product_id"] = int(best_pid)
    return float(best_ts), info
