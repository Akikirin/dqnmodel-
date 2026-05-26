"""
Full analysis pipeline: adaptive fuzzy -> FAR -> TOPSIS -> DQN
Exports: fuzzy classes, FAR, TOPSIS, DQN (state, reward, Q-values, best action)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .adaptive_fuzzy import AdaptiveFuzzyBank
from .config import FAR_CONSEQUENT_FEATURE, OUTPUT_DIR, REWARD_CRITERIA, STATE_FEATURES, TrainConfig
from .data import load_dataset, save_metaverse_artifacts
from .dqn_agent import DQNAgent
from .environment import RecommendationEnv
from .fuzzy_rules import FuzzyAssociationRules
from .fuzzy_topsis import (
    FuzzyTOPSIS,
    build_top_k_lookup,
    export_top_k_per_customer,
    topsis_results_or_outcomes,
)
from .integration import ActionSelector


def _inverse_map(m: dict) -> dict:
    return {v: k for k, v in m.items()}


def run_full_analysis(cfg: TrainConfig | None = None) -> Path:
    from .analysis_core import run_from_csv_path

    cfg = cfg or TrainConfig()
    out_dir = OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    run_from_csv_path(cfg, out_dir)
    return out_dir


def run_full_analysis_legacy(cfg: TrainConfig | None = None) -> Path:
    cfg = cfg or TrainConfig()
    out_dir = OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    states_df, outcomes_df, catalog, interactions_df, meta = load_dataset(cfg)
    save_metaverse_artifacts(out_dir, states_df, outcomes_df, catalog, meta)

    if interactions_df is None:
        raise ValueError("Real CSV interactions required for full analysis")

    n_products = meta["n_products"]
    n_customers = meta["n_customers"]
    prod_inv = _inverse_map(meta["product_map"])
    cust_inv = _inverse_map(meta["customer_map"])

    print(f"Data: {n_customers} customers, {n_products} products, {len(interactions_df)} rows")

    # ── 2. Adaptive fuzzy classes (fit per parameter from data) ──
    state_fuzzy = AdaptiveFuzzyBank()
    state_fuzzy.fit_dataframe(interactions_df, STATE_FEATURES)

    criteria_fuzzy = AdaptiveFuzzyBank()
    criteria_fuzzy.fit_dataframe(interactions_df, REWARD_CRITERIA)

    fuzzy_classes_df = pd.concat(
        [state_fuzzy.export_summary(), criteria_fuzzy.export_summary()],
        ignore_index=True,
    )
    fuzzy_classes_df.to_csv(out_dir / "adaptive_fuzzy_classes.csv", index=False)
    state_fuzzy.save_json(out_dir / "adaptive_fuzzy_state.json")
    criteria_fuzzy.save_json(out_dir / "adaptive_fuzzy_criteria.json")

    # ── 3. Fuzzy TOPSIS (rank all products per customer) ───────────
    topsis = FuzzyTOPSIS(fuzzy_bank=criteria_fuzzy)
    topsis_results = topsis.evaluate_outcomes_by_customer(outcomes_df)
    topsis_results["product_code"] = topsis_results["product_id"].map(prod_inv)
    topsis_results["customer_code"] = topsis_results["customer_id"].map(cust_inv)
    topsis_results.to_csv(out_dir / "fuzzy_topsis_results.csv", index=False)
    topsis.export_best_per_customer(topsis_results, prod_inv, cust_inv).to_csv(
        out_dir / "fuzzy_topsis_best_per_customer.csv", index=False
    )
    export_top_k_per_customer(
        topsis_results, k=cfg.slate_size, prod_inv=prod_inv, cust_inv=cust_inv
    ).to_csv(out_dir / f"fuzzy_topsis_top{cfg.slate_size}_per_customer.csv", index=False)
    topsis_best = topsis.export_best_per_step(topsis_results, states_df, prod_inv, cust_inv)
    topsis_best.to_csv(out_dir / "fuzzy_topsis_best_per_step.csv", index=False)

    # ── 4. Fuzzy Association Rules (state params -> purchase_intention) ──
    purchase_fuzzy = AdaptiveFuzzyBank()
    purchase_fuzzy.fit_dataframe(interactions_df, [FAR_CONSEQUENT_FEATURE])
    far = FuzzyAssociationRules(
        fuzzy_bank=state_fuzzy,
        consequent_fuzzy_bank=purchase_fuzzy,
        min_support=0.015,
        min_confidence=0.4,
    )
    far.fit(
        states_df,
        outcomes_df,
        interactions_df=interactions_df,
    )
    far_rules_df = far.rule_summary()
    far_rules_df.to_csv(out_dir / "fuzzy_association_rules.csv", index=False)

    far_detail = far.classify_interactions(interactions_df)
    far_detail["product_code"] = far_detail["product_id"].map(prod_inv)
    far_detail["customer_code"] = far_detail["customer_id"].map(cust_inv)
    far_detail.to_csv(out_dir / "fuzzy_association_rules_detail.csv", index=False)

    # ── 5. Train DQN (full fusion) + export per-step decisions ───
    train_hist, agent = _train_dqn_full_fusion(
        cfg, states_df, outcomes_df, far, topsis, n_products, out_dir
    )
    pd.DataFrame(train_hist).to_csv(out_dir / "dqn_training_history.csv", index=False)

    dqn_rows, qvalue_rows = _export_dqn_decisions(
        cfg, agent, states_df, outcomes_df, far, topsis, topsis_results, prod_inv, cust_inv
    )
    dqn_df = pd.DataFrame(dqn_rows)
    dqn_df.to_csv(out_dir / "dqn_results.csv", index=False)
    pd.DataFrame(qvalue_rows).to_csv(out_dir / "dqn_q_values.csv", index=False)

    # ── 6. Combined summary per customer-step ────────────────────
    combined = dqn_df.merge(
        topsis_best,
        on=["customer_id", "step"],
        how="left",
        suffixes=("", "_topsis_best"),
    )
    combined.to_csv(out_dir / "combined_results.csv", index=False)

    from .fuzzy_topsis import compute_topsis_quality_metrics

    summary = {
        "data_source": meta.get("source"),
        "n_customers": n_customers,
        "n_products": n_products,
        "n_fuzzy_rules": len(far.rules),
        "far_score_threshold": getattr(far, "_score_threshold", None),
        "dqn_final_reward_mean": float(np.mean(train_hist["episode_reward"][-20:])),
        "output_files": [
            "adaptive_fuzzy_classes.csv",
            "fuzzy_association_rules.csv",
            "fuzzy_topsis_results.csv",
            "dqn_results.csv",
            "dqn_q_values.csv",
            "combined_results.csv",
        ],
    }
    summary.update(compute_topsis_quality_metrics(topsis_results))
    with open(out_dir / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone. Outputs in: {out_dir}")
    for k in summary["output_files"]:
        print(f"  - {k}")
    return out_dir


def _train_dqn_full_fusion(
    cfg: TrainConfig,
    states_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    far: FuzzyAssociationRules,
    topsis: FuzzyTOPSIS,
    n_products: int,
    out_dir: Path,
) -> tuple[dict, DQNAgent]:
    score_lookup = topsis.score_lookup()
    env = RecommendationEnv(
        states_df,
        outcomes_df,
        n_products,
        topsis=topsis,
        topsis_score_lookup=score_lookup,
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
    history = {"episode_reward": [], "loss": [], "epsilon": []}
    epsilon = cfg.epsilon_start

    top5_lookup = build_top_k_lookup(topsis._results_df, k=cfg.slate_size) if getattr(
        topsis, "_results_df", None
    ) is not None else {}

    selector = ActionSelector(
        mode="full_fusion",
        agent=agent,
        rules=far,
        topsis=topsis,
        outcomes_lookup=outcomes_lookup,
        outcomes_df=outcomes_df,
        topsis_results_df=topsis_results_or_outcomes(topsis, outcomes_df),
        recommended_lookup=topsis.recommended_lookup(),
        top_k_lookup=top5_lookup,
        slate_size=cfg.slate_size,
    )

    for ep in tqdm(range(cfg.episodes), desc="DQN train [full_fusion]"):
        cust_idx = ep % len(env.customer_ids)
        state = env.reset(customer_index=cust_idx)
        total_r = 0.0
        losses = []
        selector.customer_id = env.customer_ids[cust_idx]

        done = False
        steps = 0
        while not done and steps < cfg.max_steps:
            selector.step = env._step
            slate, _ = selector.select_slate(state, epsilon, n_products)
            next_state, reward, done, _ = env.step_slate(slate)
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
        history["loss"].append(float(np.mean(losses)) if losses else 0.0)
        history["epsilon"].append(epsilon)

    torch.save(agent.policy.state_dict(), out_dir / "dqn_model.pt")
    return history, agent


def _export_dqn_decisions(
    cfg: TrainConfig,
    agent: DQNAgent,
    states_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    far: FuzzyAssociationRules,
    topsis: FuzzyTOPSIS,
    topsis_results: pd.DataFrame,
    prod_inv: dict,
    cust_inv: dict,
    state_features: list[str] | None = None,
    customer_ids: list[int] | None = None,
    split: str = "all",
) -> tuple[list[dict], list[dict]]:
    state_feats = state_features or getattr(cfg, "state_features", STATE_FEATURES)
    cust_list = customer_ids or sorted(states_df["customer_id"].unique().tolist())
    score_lookup = topsis.score_lookup(topsis_results)
    top5_lookup = build_top_k_lookup(topsis_results, k=getattr(cfg, "slate_size", 5))
    env = RecommendationEnv(
        states_df,
        outcomes_df,
        agent.n_actions,
        topsis=topsis,
        topsis_score_lookup=score_lookup,
        customer_ids=cust_list,
        max_steps=cfg.max_steps,
        state_features=state_feats,
        reward_criteria=getattr(cfg, "reward_criteria", None),
        **cfg.slate_env_kwargs(),
    )
    outcomes_lookup = outcomes_df.set_index(["customer_id", "product_id"])
    selector = ActionSelector(
        mode=getattr(cfg, "integration_mode", "full_fusion"),
        agent=agent,
        rules=far,
        topsis=topsis,
        outcomes_lookup=outcomes_lookup,
        outcomes_df=outcomes_df,
        topsis_results_df=topsis_results,
        recommended_lookup=topsis.recommended_lookup(topsis_results),
        top_k_lookup=top5_lookup,
        reward_criteria=getattr(cfg, "reward_criteria", None),
        slate_size=getattr(cfg, "slate_size", 5),
    )

    dqn_rows: list[dict] = []
    qvalue_rows: list[dict] = []

    topsis_lookup = topsis_results.set_index(["customer_id", "product_id"])

    for cust_idx, cid in enumerate(cust_list):
        state = env.reset(customer_index=cust_idx)
        selector.customer_id = cid
        done = False
        step = 0

        while not done and step < cfg.max_steps:
            q = agent.q_values(state)
            best_action = int(np.argmax(q))
            best_q = float(q[best_action])

            selector.step = env._step
            slate, meta = selector.select_slate(state, epsilon=0.0, n_products=agent.n_actions)
            allowed = far.allowed_actions(
                state,
                agent.n_actions,
                outcomes_df=outcomes_df,
                customer_id=env._customer_id,
            )

            next_state, reward, done, info = env.step_slate(slate)
            action = slate[0] if slate else 0

            state_values = {}
            state_classes = {}
            for i, f in enumerate(state_feats):
                state_values[f] = float(state[i])
                if far.fuzzy_bank and f in far.fuzzy_bank.parameters:
                    dc = far.fuzzy_bank.get(f).dominant_class(float(state[i]))
                    state_classes[f"{f}_fuzzy_class"] = dc
                    state_classes[f"{f}_fuzzy_HML"] = {"low": "L", "medium": "M", "high": "H"}.get(dc, "M")

            topsis_at_action = None
            recommended_p = topsis.recommended_lookup(topsis_results).get(int(cid))
            try:
                topsis_at_action = float(topsis_lookup.loc[(cid, action), "topsis_score"])
            except Exception:
                pass

            row = {
                "split": split,
                "customer_id": cid,
                "customer_code": cust_inv.get(cid, cid),
                "step": step,
                "state_vector": json.dumps(state.tolist()),
                "reward": reward,
                "slate_reward": reward,
                "slate_hybrid_hit": int(bool(info.get("slate_hybrid_hit", False))),
                "slate": json.dumps([int(p) for p in slate]),
                "best_action": best_action,
                "best_action_code": prod_inv.get(best_action, best_action),
                "best_q_value": best_q,
                "dqn_selected_action": action,
                "dqn_selected_action_code": prod_inv.get(action, action),
                "selected_q_value": float(q[action]),
                "far_allowed_count": len(allowed),
                "fusion_path": meta.get("path", ""),
                **state_values,
                **state_classes,
            }
            for j, pid in enumerate(slate[: getattr(cfg, "slate_size", 5)]):
                row[f"slate_product_{j + 1}"] = int(pid)
                row[f"slate_product_{j + 1}_code"] = prod_inv.get(pid, pid)
            if topsis_at_action is not None:
                row["topsis_score_selected_product"] = topsis_at_action
            top5 = top5_lookup.get(int(cid), [])
            if top5:
                row["matches_topsis_top5"] = int(bool(set(slate) & set(top5)))
            if recommended_p is not None:
                row["topsis_recommended_product"] = int(recommended_p)
                row["topsis_recommended_product_code"] = prod_inv.get(recommended_p, recommended_p)
                row["matches_topsis_recommendation"] = int(action) == int(recommended_p)
            if info.get("reward_product_id") is not None:
                row["reward_product_id"] = int(info["reward_product_id"])
            dqn_rows.append(row)

            slate_set = set(slate)
            for pid in range(agent.n_actions):
                qvalue_rows.append(
                    {
                        "customer_id": cid,
                        "customer_code": cust_inv.get(cid, cid),
                        "step": step,
                        "product_id": pid,
                        "product_code": prod_inv.get(pid, pid),
                        "q_value": float(q[pid]),
                        "is_best_action": int(pid == best_action),
                        "is_selected_action": int(pid in slate_set),
                    }
                )

            step += 1
            state = next_state if not done else state

    return dqn_rows, qvalue_rows
