"""Retail recommendation MDP with configurable state/criteria features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import REWARD_CRITERIA, STATE_FEATURES
from .data import criteria_vector, state_vector
from .fuzzy_topsis import FuzzyTOPSIS, build_topsis_score_lookup
from .slate_reward import build_purchase_intention_lookup, compute_slate_reward


class RecommendationEnv:
    def __init__(
        self,
        states_df: pd.DataFrame,
        outcomes_df: pd.DataFrame,
        n_products: int,
        topsis: FuzzyTOPSIS | None = None,
        topsis_score_lookup: dict[tuple[int, int], float] | None = None,
        customer_ids: list[int] | None = None,
        max_steps: int | None = None,
        state_features: list[str] | None = None,
        reward_criteria: list[str] | None = None,
        slate_size: int = 5,
        slate_reward_mode: str = "hybrid",
        purchase_intention_high_threshold: float = 0.66,
    ):
        self.states_df = states_df
        self.outcomes_df = outcomes_df
        self.n_products = n_products
        self.max_steps = max_steps
        self.state_features = state_features or STATE_FEATURES
        self.reward_criteria = reward_criteria or REWARD_CRITERIA
        self.slate_size = max(1, int(slate_size))
        self.slate_reward_mode = slate_reward_mode
        self.pi_threshold = float(purchase_intention_high_threshold)
        self.topsis = topsis or FuzzyTOPSIS(criteria_names=self.reward_criteria)
        self.customer_ids = customer_ids or sorted(states_df["customer_id"].unique().tolist())
        self.state_dim = len(self.state_features)
        self._outcome_lookup = outcomes_df.set_index(["customer_id", "product_id"])
        self._cust_idx = 0
        self._step = 0
        self._customer_id = self.customer_ids[0]
        self._pi_lookup = build_purchase_intention_lookup(outcomes_df)

        if topsis_score_lookup is not None:
            self._topsis_lookup = topsis_score_lookup
        elif topsis is not None and getattr(topsis, "_results_df", None) is not None:
            self._topsis_lookup = topsis.score_lookup()
        else:
            self._topsis_lookup = self._build_lookup_from_outcomes()

    def _build_lookup_from_outcomes(self) -> dict[tuple[int, int], float]:
        """Precompute per-customer TOPSIS scores for all products."""
        results = self.topsis.evaluate_outcomes_by_customer(self.outcomes_df)
        return build_topsis_score_lookup(results)

    def _reward_for_action(self, product_id: int) -> float:
        key = (int(self._customer_id), int(product_id))
        if key in self._topsis_lookup:
            return float(self._topsis_lookup[key])
        row = self._get_outcome_row(product_id)
        cust = self.outcomes_df[self.outcomes_df["customer_id"] == self._customer_id]
        mat = cust[self.reward_criteria].values.astype(float)
        scores = self.topsis.score_batch(mat)
        idx = cust["product_id"].values == product_id
        if idx.any():
            return float(scores[np.where(idx)[0][0]])
        return 0.0

    def _reward_for_slate(self, slate: list[int]) -> tuple[float, dict]:
        trimmed = list(dict.fromkeys(int(p) for p in slate))[: self.slate_size]
        while len(trimmed) < self.slate_size and trimmed:
            trimmed.append(trimmed[-1])
        return compute_slate_reward(
            self._customer_id,
            trimmed,
            self._topsis_lookup,
            self._pi_lookup,
            slate_reward_mode=self.slate_reward_mode,
            pi_threshold=self.pi_threshold,
        )

    def _customer_max_step(self, customer_id: int) -> int:
        cust_steps = self.states_df[self.states_df.customer_id == customer_id]["step"]
        return int(cust_steps.max())

    def reset(self, customer_index: int | None = None) -> np.ndarray:
        if customer_index is not None:
            self._cust_idx = customer_index % len(self.customer_ids)
        self._customer_id = self.customer_ids[self._cust_idx]
        self._step = 0
        self._max_step = self._customer_max_step(self._customer_id)
        if self.max_steps is not None:
            self._max_step = min(self._max_step, self.max_steps)
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        row = self.states_df[
            (self.states_df.customer_id == self._customer_id)
            & (self.states_df.step == self._step)
        ].iloc[0]
        return state_vector(row, self.state_features)

    def _get_outcome_row(self, product_id: int) -> pd.Series:
        key = (self._customer_id, product_id)
        try:
            row = self._outcome_lookup.loc[key]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            return row
        except KeyError:
            return self.outcomes_df.iloc[0]

    def _advance_step(self) -> tuple[np.ndarray, bool]:
        self._step += 1
        done = self._step > self._max_step
        next_state = (
            np.zeros(self.state_dim, dtype=np.float32)
            if done
            else self._get_state()
        )
        return next_state, done

    def step(self, product_id: int) -> tuple[np.ndarray, float, bool, dict]:
        """Single-product step (legacy); equivalent to slate of one."""
        return self.step_slate([int(product_id)])

    def step_slate(
        self, slate: list[int]
    ) -> tuple[np.ndarray, float, bool, dict]:
        slate = [int(p) for p in slate[: self.slate_size]]
        reward, rinfo = self._reward_for_slate(slate)

        info = {
            "customer_id": self._customer_id,
            "step": self._step,
            "slate": slate,
            "slate_size": len(slate),
            "topsis_reward": reward,
            **rinfo,
        }
        if len(slate) == 1:
            row = self._get_outcome_row(slate[0])
            criteria = criteria_vector(row, self.reward_criteria)
            info["product_id"] = slate[0]
            info["criteria"] = dict(zip(self.reward_criteria, criteria.tolist()))

        next_state, done = self._advance_step()
        return next_state, float(reward), done, info
