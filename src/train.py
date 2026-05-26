"""Train DQN under integration modes; random_recommend is eval-only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import FAR_CONSEQUENT_FEATURE, NON_TRAINED_MODES, OUTPUT_DIR, REWARD_CRITERIA, TrainConfig
from .data import load_dataset, save_metaverse_artifacts
from .dqn_agent import DQNAgent
from .environment import RecommendationEnv
from .adaptive_fuzzy import AdaptiveFuzzyBank
from .config import STATE_FEATURES
from .fuzzy_rules import FuzzyAssociationRules
from .fuzzy_topsis import FuzzyTOPSIS, topsis_results_or_outcomes
from .integration import ActionSelector


def _build_adaptive_fuzzy(interactions_df: pd.DataFrame) -> tuple[AdaptiveFuzzyBank, AdaptiveFuzzyBank, AdaptiveFuzzyBank, FuzzyTOPSIS, FuzzyAssociationRules]:
    state_bank = AdaptiveFuzzyBank().fit_dataframe(interactions_df, STATE_FEATURES)
    crit_bank = AdaptiveFuzzyBank().fit_dataframe(interactions_df, REWARD_CRITERIA)
    purchase_bank = AdaptiveFuzzyBank().fit_dataframe(interactions_df, [FAR_CONSEQUENT_FEATURE])
    topsis = FuzzyTOPSIS(fuzzy_bank=crit_bank)
    far = FuzzyAssociationRules(fuzzy_bank=state_bank, consequent_fuzzy_bank=purchase_bank)
    return state_bank, crit_bank, purchase_bank, topsis, far


def _precompute_topsis_scores(df: pd.DataFrame, topsis: FuzzyTOPSIS | None = None) -> pd.Series:
    topsis = topsis or FuzzyTOPSIS()
    scores = []
    for _, row in df.iterrows():
        crit = row[REWARD_CRITERIA].values.astype(float)
        scores.append(topsis.score(crit))
    return pd.Series(scores, index=df.index)


def train_mode(
    mode: str,
    cfg: TrainConfig,
    states_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    rules: FuzzyAssociationRules,
    topsis: FuzzyTOPSIS,
    n_products: int,
) -> dict:
    env = RecommendationEnv(
        states_df,
        outcomes_df,
        n_products,
        topsis=topsis,
        max_steps=cfg.max_steps,
        **cfg.slate_env_kwargs(),
    )
    agent = DQNAgent(
        state_dim=env.state_dim,
        n_actions=n_products,
        lr=cfg.lr,
        gamma=cfg.gamma,
        hidden_dim=cfg.hidden_dim,
        buffer_size=cfg.buffer_size,
    )

    outcomes_lookup = outcomes_df.set_index(["customer_id", "product_id"])
    history = {
        "episode_reward": [],
        "episode_steps": [],
        "epsilon": [],
        "loss": [],
        "mode": mode,
    }

    epsilon = cfg.epsilon_start
    n_customers = len(env.customer_ids)

    for ep in tqdm(range(cfg.episodes), desc=f"Train [{mode}]"):
        cust_idx = ep % n_customers
        state = env.reset(customer_index=cust_idx)
        total_r = 0.0
        losses = []
        steps = 0

        selector = ActionSelector(
            mode=mode,
            agent=agent,
            rules=rules if mode in ("far_dqn", "full_fusion", "topsis_recommend") else None,
            topsis=topsis,
            outcomes_lookup=outcomes_lookup,
            outcomes_df=outcomes_df,
            topsis_results_df=topsis_results_or_outcomes(topsis, outcomes_df),
            customer_id=env.customer_ids[cust_idx],
            step=0,
            slate_size=cfg.slate_size,
        )

        done = False
        while not done and steps < cfg.max_steps:
            selector.customer_id = env._customer_id
            selector.step = env._step
            slate, _ = selector.select_slate(state, epsilon, n_products)
            next_state, reward, done, info = env.step_slate(slate)

            agent.push_slate_transitions(state, slate, reward, next_state, done)
            loss = agent.learn(cfg.batch_size)
            if loss is not None:
                losses.append(loss)

            state = next_state
            total_r += reward
            steps += 1

        if ep % cfg.target_update == 0:
            agent.update_target()

        epsilon = max(cfg.epsilon_end, epsilon * cfg.epsilon_decay)
        history["episode_reward"].append(total_r)
        history["episode_steps"].append(steps)
        history["epsilon"].append(epsilon)
        history["loss"].append(float(np.mean(losses)) if losses else 0.0)

    return history


def run_training(cfg: TrainConfig | None = None) -> Path:
    cfg = cfg or TrainConfig()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    states_df, outcomes_df, catalog, interactions_df, meta = load_dataset(cfg)
    save_metaverse_artifacts(OUTPUT_DIR, states_df, outcomes_df, catalog, meta)

    n_products = meta["n_products"]
    n_customers = meta["n_customers"]
    print(f"Loaded {meta.get('source')}: {n_customers} customers, {n_products} products, {meta.get('n_rows', '?')} rows")

    if interactions_df is not None:
        _, crit_bank, _, topsis, rules = _build_adaptive_fuzzy(interactions_df)
    else:
        topsis = FuzzyTOPSIS()
        rules = FuzzyAssociationRules()
    rules.fit(
        states_df,
        outcomes_df,
        interactions_df=interactions_df,
    )
    rules.rule_summary().to_csv(OUTPUT_DIR / "fuzzy_rules.csv", index=False)

    all_histories = {}
    for mode in cfg.integration_modes:
        if mode in NON_TRAINED_MODES:
            continue
        np.random.seed(cfg.seed)
        hist = train_mode(
            mode, cfg, states_df, outcomes_df, rules, topsis, n_products
        )
        all_histories[mode] = hist
        pd.DataFrame(hist).to_csv(OUTPUT_DIR / f"train_{mode}.csv", index=False)

    with open(OUTPUT_DIR / "training_summary.json", "w") as f:
        summary = {
            "data_source": meta.get("source"),
            "n_customers": n_customers,
            "n_products": n_products,
            "modes": {
                mode: {
                    "final_reward_mean": float(np.mean(hist["episode_reward"][-20:])),
                    "final_reward_std": float(np.std(hist["episode_reward"][-20:])),
                }
                for mode, hist in all_histories.items()
            },
        }
        json.dump(summary, f, indent=2)

    return OUTPUT_DIR
