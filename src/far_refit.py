"""Re-mine FAR rules from saved run outputs with new support/confidence."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .adaptive_fuzzy import AdaptiveFuzzyBank, ParameterFuzzyClass, TriangularMF
from .config import FAR_CONSEQUENT_FEATURE, STATE_FEATURES
from .fuzzy_rules import FuzzyAssociationRules


def _load_fuzzy_bank(json_path: Path) -> AdaptiveFuzzyBank:
    bank = AdaptiveFuzzyBank()
    if not json_path.exists():
        return bank
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for name, spec in data.items():
        mfs = {
            label: TriangularMF(mf["a"], mf["b"], mf["c"])
            for label, mf in spec["membership_functions"].items()
        }
        bank.parameters[name] = ParameterFuzzyClass(
            name=name,
            mfs=mfs,
            percentiles=spec.get("percentiles", {}),
            data_min=spec.get("data_min", 0),
            data_max=spec.get("data_max", 1),
        )
    return bank


def remine_far_rules(
    results_dir: Path,
    min_support: float,
    min_confidence: float,
    state_features: list[str],
    max_itemset_size: int | None = None,
) -> pd.DataFrame:
    results_dir = Path(results_dir)
    interactions = pd.read_csv(results_dir / "interactions_processed.csv")

    state_fuzzy = _load_fuzzy_bank(results_dir / "adaptive_fuzzy_state.json")
    purchase_fuzzy = _load_fuzzy_bank(results_dir / "adaptive_fuzzy_criteria.json")
    if FAR_CONSEQUENT_FEATURE not in purchase_fuzzy.parameters:
        purchase_fuzzy.fit_dataframe(interactions, [FAR_CONSEQUENT_FEATURE])

    far = FuzzyAssociationRules(
        fuzzy_bank=state_fuzzy,
        consequent_fuzzy_bank=purchase_fuzzy,
        min_support=min_support,
        min_confidence=min_confidence,
        state_features=state_features or STATE_FEATURES,
        consequent_feature=FAR_CONSEQUENT_FEATURE,
        max_itemset_size=max_itemset_size or len(state_features or STATE_FEATURES),
    )
    far.fit(
        states_df=pd.DataFrame(),
        outcomes_df=pd.DataFrame(),
        interactions_df=interactions,
    )
    return far.rule_summary()
