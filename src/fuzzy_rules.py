"""Fuzzy Association Rules: state parameters -> purchase_intention (H/M/L)."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from .adaptive_fuzzy import AdaptiveFuzzyBank
from .config import (
    FAR_ANTECEDENT_FEATURES,
    FAR_CONSEQUENT_FEATURE,
    FEATURE_DISPLAY_NAMES,
    STATE_FEATURES,
)

CLASS_TO_HML = {"low": "L", "medium": "M", "high": "H", "L": "L", "M": "M", "H": "H"}


class FuzzyAssociationRules:
    """
    Mines fuzzy rules from data:
      IF (eye_fixation_time) is (H|M|L) [AND ...]  THEN (purchase_intention) is (H|M|L)

    Antecedents: eye_fixation_time, product_interaction_time, immersive_time,
                 avatar_interaction_time (internal: gaze_duration, etc.)
    Consequent: purchase_intention
    """

    def __init__(
        self,
        fuzzy_bank: AdaptiveFuzzyBank | None = None,
        consequent_fuzzy_bank: AdaptiveFuzzyBank | None = None,
        min_support: float = 0.02,
        min_confidence: float = 0.45,
        state_features: list[str] | None = None,
        consequent_feature: str = FAR_CONSEQUENT_FEATURE,
        max_itemset_size: int | None = None,
    ):
        self.fuzzy_bank = fuzzy_bank
        self.consequent_fuzzy_bank = consequent_fuzzy_bank or fuzzy_bank
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.state_features = state_features or list(FAR_ANTECEDENT_FEATURES)
        self.consequent_feature = consequent_feature
        self.max_itemset_size = max_itemset_size or len(self.state_features)
        self.rules: list[dict] = []

    @staticmethod
    def to_hml(class_name: str) -> str:
        return CLASS_TO_HML.get(str(class_name).lower(), str(class_name).upper()[:1])

    @staticmethod
    def feature_display(name: str) -> str:
        return FEATURE_DISPLAY_NAMES.get(name, name)

    def _linguistic_hml(self, row: pd.Series, feature: str, bank: AdaptiveFuzzyBank | None = None) -> str:
        bank = bank or self.fuzzy_bank
        val = float(np.clip(row[feature], 0, 1))
        if bank and feature in bank.parameters:
            raw = bank.get(feature).dominant_class(val)
        else:
            raw = "low" if val < 0.33 else ("medium" if val < 0.66 else "high")
        return self.to_hml(raw)

    def _row_state_labels(self, row: pd.Series) -> dict[str, str]:
        return {f: self._linguistic_hml(row, f, self.fuzzy_bank) for f in self.state_features}

    def _format_antecedent(self, itemset: tuple[tuple[str, str], ...]) -> str:
        parts = [
            f"({self.feature_display(f)}) is ({c})"
            for f, c in sorted(itemset, key=lambda x: x[0])
        ]
        return " AND ".join(parts)

    @staticmethod
    def format_fuzzy_rule(
        antecedent: tuple[tuple[str, str], ...],
        purchase_class: str,
    ) -> str:
        parts = [
            f"({FEATURE_DISPLAY_NAMES.get(f, f)}) is ({c})"
            for f, c in sorted(antecedent, key=lambda x: x[0])
        ]
        ant = " AND ".join(parts)
        cons_name = FEATURE_DISPLAY_NAMES.get(FAR_CONSEQUENT_FEATURE, "purchase_intention")
        return f"If {ant}, Then ({cons_name}) is ({purchase_class})"

    def fit(
        self,
        states_df: pd.DataFrame,
        outcomes_df: pd.DataFrame,
        topsis_scores: pd.Series | None = None,
        score_threshold: float | None = None,
        interactions_df: pd.DataFrame | None = None,
        product_map: dict | None = None,
    ) -> "FuzzyAssociationRules":
        """
        Mine rules on all interactions (values already clipped to >= 0 and normalized).
        Consequent = purchase_intention linguistic class (H/M/L).
        """
        if interactions_df is not None:
            merged = interactions_df.copy()
            n_total = max(len(interactions_df), 1)
        else:
            merge_on = ["customer_id", "step"] if "step" in outcomes_df.columns else ["customer_id"]
            merged = outcomes_df.merge(states_df, on=merge_on, how="inner")
            n_total = max(len(merged), 1)

        if self.consequent_feature not in merged.columns:
            raise ValueError(f"Consequent column missing: {self.consequent_feature}")

        pair_counts: dict[tuple, int] = defaultdict(int)
        antecedent_counts: dict[tuple, int] = defaultdict(int)

        for _, row in merged.iterrows():
            state_labels = self._row_state_labels(row)
            purchase_hml = self._linguistic_hml(
                row, self.consequent_feature, self.consequent_fuzzy_bank
            )

            for k in range(1, min(self.max_itemset_size, len(self.state_features)) + 1):
                for feat_combo in combinations(self.state_features, k):
                    itemset = tuple(sorted((f, state_labels[f]) for f in feat_combo))
                    consequent = purchase_hml
                    pair_counts[(itemset, consequent)] += 1
                    antecedent_counts[itemset] += 1

        self.rules = []
        for (itemset, purchase_hml), cnt in pair_counts.items():
            support = cnt / n_total
            confidence = cnt / max(antecedent_counts[itemset], 1)
            if support >= self.min_support and confidence >= self.min_confidence:
                ant_str = self._format_antecedent(itemset)
                fuzzy_text = self.format_fuzzy_rule(itemset, purchase_hml)
                self.rules.append(
                    {
                        "antecedent": itemset,
                        "itemset_size": len(itemset),
                        "antecedent_str": ant_str,
                        "fuzzy_rule": fuzzy_text,
                        "consequent_purchase_intention": purchase_hml,
                        "support": support,
                        "confidence": confidence,
                        "lift": confidence / max(support, 1e-9),
                    }
                )

        self.rules.sort(
            key=lambda r: (r["itemset_size"], r["confidence"], r["support"]),
            reverse=True,
        )
        return self

    def _matches_antecedent(self, state_labels: dict[str, str], itemset: tuple) -> bool:
        return all(state_labels.get(f) == c for f, c in itemset)

    def allowed_actions(
        self,
        state: np.ndarray,
        n_products: int,
        outcomes_df: pd.DataFrame | None = None,
        customer_id: int | None = None,
    ) -> np.ndarray:
        """
        If purchase-intention rules match, prefer products with high purchase_intention
        for this customer; otherwise allow all actions.
        """
        if not self.rules or outcomes_df is None or customer_id is None:
            return np.arange(n_products)

        row_state = pd.Series(dict(zip(self.state_features, state)))
        state_labels = self._row_state_labels(row_state)

        matched_consequents = {
            r["consequent_purchase_intention"]
            for r in self.rules
            if self._matches_antecedent(state_labels, r["antecedent"])
        }
        if not matched_consequents:
            return np.arange(n_products)

        # Map consequent H/M/L to numeric purchase_intention threshold on normalized scale
        cust_rows = outcomes_df[outcomes_df["customer_id"] == customer_id]
        if cust_rows.empty:
            return np.arange(n_products)

        allowed = set()
        for _, prow in cust_rows.iterrows():
            pclass = self._linguistic_hml(
                prow, self.consequent_feature, self.consequent_fuzzy_bank
            )
            if pclass in matched_consequents:
                allowed.add(int(prow["product_id"]))

        if not allowed:
            return np.arange(n_products)
        return np.array(sorted(allowed))

    def rule_summary(self) -> pd.DataFrame:
        columns = [
            "rule_id",
            "itemset_size",
            "fuzzy_rule",
            "antecedent",
            "consequent_purchase_intention",
            "support",
            "confidence",
            "lift",
        ]
        rows = []
        for r in self.rules:
            rows.append(
                {
                    "rule_id": len(rows) + 1,
                    "itemset_size": r["itemset_size"],
                    "fuzzy_rule": r["fuzzy_rule"],
                    "antecedent": r["antecedent_str"],
                    "consequent_purchase_intention": r["consequent_purchase_intention"],
                    "support": r["support"],
                    "confidence": r["confidence"],
                    "lift": r.get("lift", 0),
                }
            )
        return pd.DataFrame(rows, columns=columns)

    def classify_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for f in self.state_features:
            out[f"{FEATURE_DISPLAY_NAMES[f]}_HML"] = out.apply(
                lambda r, feat=f: self._linguistic_hml(r, feat, self.fuzzy_bank), axis=1
            )
        out[f"{FEATURE_DISPLAY_NAMES[self.consequent_feature]}_HML"] = out.apply(
            lambda r: self._linguistic_hml(r, self.consequent_feature, self.consequent_fuzzy_bank),
            axis=1,
        )

        def match_info(row):
            labels = self._row_state_labels(row)
            matched = [r for r in self.rules if self._matches_antecedent(labels, r["antecedent"])]
            pred = matched[0]["consequent_purchase_intention"] if matched else None
            return len(matched), pred

        mr = out.apply(match_info, axis=1)
        out["far_rules_matched"] = mr.apply(lambda x: x[0])
        out["far_predicted_purchase_intention"] = mr.apply(lambda x: x[1])
        return out
