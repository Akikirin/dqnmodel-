"""
Integration modes:
  random_recommend — Uniform random slate (no training; lower bound)
  baseline_dqn     — DQN only
  far_dqn          — FAR constrains actions
  topsis_reward    — TOPSIS hybrid reward in env; DQN selects slate
  topsis_recommend — Greedy TOPSIS top-k slate (optional FAR filter; legacy)
  full_fusion      — FAR filter + TOPSIS rank over candidates (+ Q), top-k slate
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import REWARD_CRITERIA
from .dqn_agent import DQNAgent
from .fuzzy_rules import FuzzyAssociationRules
from .fuzzy_topsis import FuzzyTOPSIS


class ActionSelector:
    def __init__(
        self,
        mode: str,
        agent: DQNAgent,
        rules: FuzzyAssociationRules | None = None,
        topsis: FuzzyTOPSIS | None = None,
        outcomes_lookup=None,
        outcomes_df: pd.DataFrame | None = None,
        topsis_results_df: pd.DataFrame | None = None,
        recommended_lookup: dict[int, int] | None = None,
        top_k_lookup: dict[int, list[int]] | None = None,
        customer_id: int = 0,
        step: int = 0,
        reward_criteria: list[str] | None = None,
        slate_size: int = 5,
    ):
        self.mode = mode
        self.agent = agent
        self.rules = rules
        self.topsis = topsis or FuzzyTOPSIS()
        self.outcomes_lookup = outcomes_lookup
        self.outcomes_df = outcomes_df
        self.topsis_results_df = topsis_results_df
        self.recommended_lookup = recommended_lookup or (
            topsis.recommended_lookup() if topsis else {}
        )
        self.top_k_lookup = top_k_lookup or {}
        self.customer_id = customer_id
        self.step = step
        self.reward_criteria = reward_criteria or REWARD_CRITERIA
        self.slate_size = max(1, int(slate_size))

    def _topsis_top_k_from_df(self, allowed: np.ndarray) -> list[int]:
        df = self.topsis_results_df
        if df is None:
            df = self.outcomes_df
        if df is None:
            return []
        cust = df[df["customer_id"] == self.customer_id]
        cust = cust[cust["product_id"].isin(allowed)]
        if cust.empty or "topsis_score" not in cust.columns:
            return []
        top = cust.nlargest(self.slate_size, "topsis_score")
        return top["product_id"].astype(int).tolist()

    def _topsis_recommend_slate(self, allowed: np.ndarray) -> list[int]:
        preset = self.top_k_lookup.get(int(self.customer_id), [])
        slate = [int(p) for p in preset if int(p) in allowed]
        if len(slate) >= self.slate_size:
            return slate[: self.slate_size]
        extra = self._topsis_top_k_from_df(allowed)
        for pid in extra:
            if pid not in slate:
                slate.append(pid)
            if len(slate) >= self.slate_size:
                break
        if slate:
            return slate[: self.slate_size]
        if len(allowed) > 0:
            return [int(p) for p in allowed[: self.slate_size]]
        return [0]

    def select_slate(
        self,
        state: np.ndarray,
        epsilon: float,
        n_products: int,
    ) -> tuple[list[int], dict]:
        meta: dict = {"mode": self.mode, "slate_size": self.slate_size}
        allowed = np.arange(n_products)

        if self.mode in ("far_dqn", "full_fusion", "topsis_recommend") and self.rules is not None:
            allowed = self.rules.allowed_actions(
                state,
                n_products,
                outcomes_df=self.outcomes_df,
                customer_id=self.customer_id,
            )
            meta["allowed_count"] = len(allowed)

        if self.mode == "random_recommend":
            pool = list(range(n_products))
            if len(pool) >= self.slate_size:
                slate = [
                    int(x)
                    for x in np.random.choice(pool, self.slate_size, replace=False)
                ]
            else:
                slate = [int(p) for p in pool[: self.slate_size]]
            meta["path"] = "random_slate"
            meta["selection"] = "random"
            return slate, meta

        if self.mode == "topsis_recommend":
            if epsilon > np.random.random() and len(allowed) > self.slate_size:
                slate = [int(x) for x in np.random.choice(allowed, self.slate_size, replace=False)]
                meta["path"] = "topsis_recommend_explore"
                meta["selection"] = "explore"
            else:
                slate = self._topsis_recommend_slate(allowed)
                meta["path"] = "topsis_recommend_greedy"
                meta["selection"] = "topsis_top_k"
            meta["topsis_top_k"] = slate
            return slate, meta

        if self.mode == "far_dqn":
            slate = self.agent.select_slate(state, epsilon, allowed, k=self.slate_size)
            meta["path"] = "far_constrained_dqn_slate"
            return slate, meta

        if self.mode == "topsis_reward":
            slate = self.agent.select_slate(state, epsilon, allowed=None, k=self.slate_size)
            meta["path"] = "dqn_slate_hybrid_reward"
            return slate, meta

        if self.mode == "baseline_dqn":
            slate = self.agent.select_slate(state, epsilon, allowed=None, k=self.slate_size)
            meta["path"] = "dqn_only_slate"
            return slate, meta

        # full_fusion
        q = self.agent.q_values(state)
        candidates = list(allowed) if len(allowed) else list(range(n_products))
        meta["path"] = "dqn_far_topsis_fusion_slate"

        if epsilon > np.random.random() and len(candidates) >= self.slate_size:
            slate = [int(x) for x in np.random.choice(candidates, self.slate_size, replace=False)]
            meta["selection"] = "explore"
            return slate, meta

        rows = []
        valid_candidates = []
        for pid in candidates:
            try:
                row = self.outcomes_lookup.loc[(self.customer_id, pid)]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                crit = [float(row[c]) for c in self.reward_criteria]
            except Exception:
                crit = [0.5] * len(self.reward_criteria)
            q_norm = (q[pid] - q.min()) / (q.max() - q.min() + 1e-9)
            crit.append(q_norm)
            rows.append(crit)
            valid_candidates.append(pid)

        if not rows:
            return [int(candidates[0])], meta

        ext_names = list(self.reward_criteria) + ["dqn_q_confidence"]
        topsis_ext = FuzzyTOPSIS(
            weights=np.ones(len(ext_names)) / len(ext_names),
            criteria_names=ext_names,
            fuzzy_bank=self.topsis.fuzzy_bank if self.topsis else None,
        )
        scores = topsis_ext.score_batch(np.array(rows, dtype=float))
        order = np.argsort(-scores)
        slate = [valid_candidates[int(i)] for i in order[: self.slate_size]]
        meta["selection"] = "topsis_rank"
        meta["fusion_scores"] = scores.tolist()
        return slate, meta

    def select(
        self,
        state: np.ndarray,
        epsilon: float,
        n_products: int,
    ) -> tuple[int, dict]:
        """Legacy single action = first item in slate."""
        slate, meta = self.select_slate(state, epsilon, n_products)
        meta["slate"] = slate
        return (slate[0] if slate else 0), meta
