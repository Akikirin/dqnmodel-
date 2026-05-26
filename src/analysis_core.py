"""Core analysis: adaptive fuzzy, FAR, TOPSIS, DQN with train/test split."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .adaptive_fuzzy import AdaptiveFuzzyBank
from .config import (
    FAR_CONSEQUENT_FEATURE,
    INTEGRATION_MODE_LABELS,
    NON_TRAINED_MODES,
    REWARD_CRITERIA,
    STATE_FEATURES,
    TrainConfig,
)
from .data import (
    filter_frames_by_customers,
    load_with_train_test_split,
    save_metaverse_artifacts,
    split_customer_ids,
    subset_feature_columns,
)
from .dqn_agent import DQNAgent
from .environment import RecommendationEnv
from .fuzzy_rules import FuzzyAssociationRules
from .fuzzy_topsis import (
    FuzzyTOPSIS,
    build_recommended_product_lookup,
    build_top_k_lookup,
    build_topsis_score_lookup,
    compute_topsis_quality_metrics,
    export_top_k_per_customer,
    topsis_results_or_outcomes,
)
from .integration import ActionSelector


def _inverse_map(m: dict) -> dict:
    return {v: k for k, v in m.items()}


@dataclass
class AnalysisContext:
    states_df: pd.DataFrame
    outcomes_df: pd.DataFrame
    interactions_df: pd.DataFrame
    meta: dict
    train_customer_ids: list[int]
    test_customer_ids: list[int]
    state_features: list[str]
    reward_criteria: list[str]
    topsis: FuzzyTOPSIS
    topsis_results: pd.DataFrame
    topsis_score_lookup: dict
    recommended_lookup: dict[int, int]
    top5_lookup: dict[int, list[int]]
    far: FuzzyAssociationRules
    train_states: pd.DataFrame
    train_outcomes: pd.DataFrame
    prod_inv: dict
    cust_inv: dict


def evaluate_agent_steps(
    cfg: TrainConfig,
    agent: DQNAgent,
    states_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    far: FuzzyAssociationRules,
    topsis: FuzzyTOPSIS,
    customer_ids: list[int],
    topsis_results: pd.DataFrame,
    n_products: int,
    split: str,
    prod_inv: dict,
    cust_inv: dict,
) -> list[dict]:
    """Greedy evaluation with per-step state, action, reward for one customer split."""
    from .pipeline import _export_dqn_decisions

    rows, _ = _export_dqn_decisions(
        cfg,
        agent,
        states_df,
        outcomes_df,
        far,
        topsis,
        topsis_results,
        prod_inv,
        cust_inv,
        state_features=cfg.state_features,
        customer_ids=customer_ids,
        split=split,
    )
    return rows


def evaluate_agent(
    cfg: TrainConfig,
    agent: DQNAgent,
    states_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    far: FuzzyAssociationRules,
    topsis: FuzzyTOPSIS,
    customer_ids: list[int],
    topsis_results: pd.DataFrame,
    n_products: int,
    topsis_score_lookup: dict | None = None,
    recommended_lookup: dict | None = None,
) -> dict:
    """Evaluate greedy policy on given customers."""
    score_lookup = topsis_score_lookup or build_topsis_score_lookup(topsis_results)
    rec_lookup = recommended_lookup or build_recommended_product_lookup(topsis_results)
    top5_lookup = build_top_k_lookup(topsis_results, k=cfg.slate_size)

    env = RecommendationEnv(
        states_df,
        outcomes_df,
        n_products,
        topsis=topsis,
        topsis_score_lookup=score_lookup,
        customer_ids=customer_ids,
        max_steps=cfg.max_steps,
        state_features=cfg.state_features,
        reward_criteria=cfg.reward_criteria,
        **cfg.slate_env_kwargs(),
    )
    outcomes_lookup = outcomes_df.set_index(["customer_id", "product_id"])
    selector = ActionSelector(
        mode=cfg.integration_mode,
        agent=agent,
        rules=far,
        topsis=topsis,
        outcomes_lookup=outcomes_lookup,
        outcomes_df=outcomes_df,
        topsis_results_df=topsis_results,
        recommended_lookup=rec_lookup,
        top_k_lookup=top5_lookup,
        reward_criteria=cfg.reward_criteria,
        slate_size=cfg.slate_size,
    )

    rewards = []
    topsis_hits = 0
    topsis_total = 0
    hybrid_hits = 0
    hybrid_total = 0

    for cust_idx, cid in enumerate(customer_ids):
        state = env.reset(customer_index=cust_idx)
        selector.customer_id = cid
        done = False
        ep_reward = 0.0
        step = 0
        top5 = top5_lookup.get(int(cid), [])
        while not done and step < cfg.max_steps:
            selector.step = env._step
            slate, _ = selector.select_slate(state, epsilon=0.0, n_products=n_products)
            state, reward, done, info = env.step_slate(slate)
            ep_reward += reward
            hybrid_total += 1
            if info.get("slate_hybrid_hit"):
                hybrid_hits += 1
            if top5:
                topsis_total += 1
                if set(slate) & set(top5):
                    topsis_hits += 1
            step += 1
        rewards.append(ep_reward)

    return {
        "reward_mean": float(np.mean(rewards)) if rewards else 0.0,
        "reward_std": float(np.std(rewards)) if rewards else 0.0,
        "topsis_alignment": float(topsis_hits / topsis_total) if topsis_total else 0.0,
        "topsis_top5_hit_rate": float(topsis_hits / topsis_total) if topsis_total else 0.0,
        "slate_hybrid_hit_rate": float(hybrid_hits / hybrid_total) if hybrid_total else 0.0,
        "n_episodes": len(rewards),
    }


def _training_history_df(history: dict) -> pd.DataFrame:
    n = len(history.get("episode_reward", []))
    if n == 0:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "episode": range(1, n + 1),
            "episode_reward": history["episode_reward"],
            "loss": history["loss"],
            "epsilon": history["epsilon"],
            "train_eval_reward": history.get("train_eval_reward", [float("nan")] * n),
            "test_eval_reward": history.get("test_eval_reward", [float("nan")] * n),
        }
    )


def _train_agent(
    cfg: TrainConfig,
    states_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    far: FuzzyAssociationRules,
    topsis: FuzzyTOPSIS,
    n_products: int,
    train_customer_ids: list[int],
    out_dir: Path | None = None,
    show_progress: bool = True,
    topsis_score_lookup: dict | None = None,
    recommended_lookup: dict | None = None,
    test_customer_ids: list[int] | None = None,
    eval_states_df: pd.DataFrame | None = None,
    eval_outcomes_df: pd.DataFrame | None = None,
    topsis_results: pd.DataFrame | None = None,
) -> tuple[dict, DQNAgent, list]:
    score_lookup = topsis_score_lookup or topsis.score_lookup()
    rec_lookup = recommended_lookup or topsis.recommended_lookup()
    top5_lookup = (
        build_top_k_lookup(topsis._results_df, k=cfg.slate_size)
        if getattr(topsis, "_results_df", None) is not None
        else {}
    )

    env = RecommendationEnv(
        states_df,
        outcomes_df,
        n_products,
        topsis=topsis,
        topsis_score_lookup=score_lookup,
        customer_ids=train_customer_ids,
        max_steps=cfg.max_steps,
        state_features=cfg.state_features,
        reward_criteria=cfg.reward_criteria,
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
        "loss": [],
        "epsilon": [],
        "train_eval_reward": [],
        "test_eval_reward": [],
    }
    eval_states = eval_states_df if eval_states_df is not None else states_df
    eval_outcomes = eval_outcomes_df if eval_outcomes_df is not None else outcomes_df
    eval_every = max(1, int(cfg.eval_every))
    can_periodic_eval = (
        test_customer_ids is not None
        and topsis_results is not None
        and len(test_customer_ids) > 0
    )
    trajectory: list[dict] = []
    epsilon = cfg.epsilon_start
    state_feats = cfg.state_features

    selector = ActionSelector(
        mode=cfg.integration_mode,
        agent=agent,
        rules=far,
        topsis=topsis,
        outcomes_lookup=outcomes_lookup,
        outcomes_df=outcomes_df,
        topsis_results_df=topsis_results_or_outcomes(topsis, outcomes_df),
        recommended_lookup=rec_lookup,
        top_k_lookup=top5_lookup,
        reward_criteria=cfg.reward_criteria,
        slate_size=cfg.slate_size,
    )

    iterator = range(cfg.episodes)
    if show_progress:
        iterator = tqdm(iterator, desc="DQN training")

    for ep in iterator:
        cust_idx = ep % len(train_customer_ids)
        cid = train_customer_ids[cust_idx]
        state = env.reset(customer_index=cust_idx)
        selector.customer_id = cid
        total_r = 0.0
        losses = []
        done = False
        steps = 0
        while not done and steps < cfg.max_steps:
            selector.step = env._step
            slate, _ = selector.select_slate(state, epsilon, n_products)
            traj_row = {
                "episode": ep + 1,
                "customer_id": cid,
                "step": steps,
                "split": "train",
                "action": int(slate[0]) if slate else 0,
                "slate": json.dumps([int(p) for p in slate]),
            }
            for i, f in enumerate(state_feats):
                traj_row[f] = float(state[i])
            for j, pid in enumerate(slate[: cfg.slate_size]):
                traj_row[f"slate_product_{j + 1}"] = int(pid)
            next_state, reward, done, info = env.step_slate(slate)
            traj_row["reward"] = float(reward)
            traj_row["slate_hybrid_hit"] = bool(info.get("slate_hybrid_hit", False))
            trajectory.append(traj_row)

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
        history["train_eval_reward"].append(float("nan"))
        history["test_eval_reward"].append(float("nan"))

        ep_num = ep + 1
        if can_periodic_eval and (ep_num % eval_every == 0 or ep_num == cfg.episodes):
            train_m = evaluate_agent(
                cfg,
                agent,
                eval_states,
                eval_outcomes,
                far,
                topsis,
                train_customer_ids,
                topsis_results,
                n_products,
                topsis_score_lookup=score_lookup,
                recommended_lookup=rec_lookup,
            )
            test_m = evaluate_agent(
                cfg,
                agent,
                eval_states,
                eval_outcomes,
                far,
                topsis,
                test_customer_ids,
                topsis_results,
                n_products,
                topsis_score_lookup=score_lookup,
                recommended_lookup=rec_lookup,
            )
            history["train_eval_reward"][-1] = train_m["reward_mean"]
            history["test_eval_reward"][-1] = test_m["reward_mean"]

    if out_dir:
        torch.save(agent.policy.state_dict(), out_dir / "dqn_model.pt")
        pd.DataFrame(trajectory).to_csv(out_dir / "dqn_training_trajectory.csv", index=False)
        _training_history_df(history).to_csv(out_dir / "dqn_training_history.csv", index=False)
    return history, agent, trajectory


def _prepare_analysis_context(
    cfg: TrainConfig,
    states_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    catalog: pd.DataFrame,
    interactions_df: pd.DataFrame,
    meta: dict,
    out_dir: Path,
    train_customer_ids: list[int] | None = None,
    test_customer_ids: list[int] | None = None,
    state_features: list[str] | None = None,
    reward_criteria: list[str] | None = None,
    progress_callback=None,
) -> AnalysisContext:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_metaverse_artifacts(out_dir, states_df, outcomes_df, catalog, meta)
    state_features = state_features or cfg.state_features
    reward_criteria = reward_criteria or cfg.reward_criteria
    cfg.state_features = state_features
    cfg.reward_criteria = reward_criteria

    states_df, outcomes_df, interactions_df = subset_feature_columns(
        states_df, outcomes_df, interactions_df, state_features, reward_criteria
    )

    all_customers = sorted(interactions_df["customer_id"].unique().tolist())
    if train_customer_ids is None or test_customer_ids is None:
        train_customer_ids, test_customer_ids = split_customer_ids(
            all_customers, cfg.train_pct, cfg.test_pct, cfg.seed
        )

    train_mask = interactions_df["customer_id"].isin(train_customer_ids)
    train_interactions = interactions_df.loc[train_mask]

    if progress_callback:
        progress_callback("Fitting adaptive fuzzy classes on training data...")

    state_fuzzy = AdaptiveFuzzyBank()
    state_fuzzy.fit_dataframe(train_interactions, state_features)
    train_outcomes = outcomes_df[outcomes_df["customer_id"].isin(train_customer_ids)]
    criteria_fuzzy = AdaptiveFuzzyBank()
    criteria_fuzzy.fit_dataframe(train_outcomes, reward_criteria)
    purchase_fuzzy = AdaptiveFuzzyBank()
    purchase_fuzzy.fit_dataframe(train_interactions, [FAR_CONSEQUENT_FEATURE])

    fuzzy_classes_df = pd.concat(
        [state_fuzzy.export_summary(), criteria_fuzzy.export_summary()],
        ignore_index=True,
    )
    fuzzy_classes_df.to_csv(out_dir / "adaptive_fuzzy_classes.csv", index=False)
    state_fuzzy.save_json(out_dir / "adaptive_fuzzy_state.json")
    criteria_fuzzy.save_json(out_dir / "adaptive_fuzzy_criteria.json")

    topsis = FuzzyTOPSIS(fuzzy_bank=criteria_fuzzy, criteria_names=reward_criteria)
    topsis_results = topsis.evaluate_outcomes_by_customer(outcomes_df)
    topsis_score_lookup = build_topsis_score_lookup(topsis_results)
    recommended_lookup = build_recommended_product_lookup(topsis_results)
    top5_lookup = build_top_k_lookup(topsis_results, k=cfg.slate_size)

    prod_inv = _inverse_map(meta["product_map"])
    cust_inv = _inverse_map(meta["customer_map"])
    topsis_results = topsis_results.copy()
    topsis_results["product_code"] = topsis_results["product_id"].map(prod_inv)
    topsis_results["customer_code"] = topsis_results["customer_id"].map(cust_inv)
    topsis_results.to_csv(out_dir / "fuzzy_topsis_results.csv", index=False)
    topsis.export_best_per_customer(topsis_results, prod_inv, cust_inv).to_csv(
        out_dir / "fuzzy_topsis_best_per_customer.csv", index=False
    )
    export_top_k_per_customer(
        topsis_results, k=cfg.slate_size, prod_inv=prod_inv, cust_inv=cust_inv
    ).to_csv(out_dir / f"fuzzy_topsis_top{cfg.slate_size}_per_customer.csv", index=False)
    topsis.export_best_per_step(topsis_results, states_df, prod_inv, cust_inv).to_csv(
        out_dir / "fuzzy_topsis_best_per_step.csv", index=False
    )
    topsis.save_fpis_fnis(out_dir / "topsis_fpis_fnis.csv")
    interactions_df.to_csv(out_dir / "interactions_processed.csv", index=False)

    far = FuzzyAssociationRules(
        fuzzy_bank=state_fuzzy,
        consequent_fuzzy_bank=purchase_fuzzy,
        min_support=cfg.far_min_support,
        min_confidence=cfg.far_min_confidence,
        state_features=state_features,
        consequent_feature=FAR_CONSEQUENT_FEATURE,
    )
    far.fit(
        states_df,
        outcomes_df,
        interactions_df=interactions_df,
    )
    rules_df = far.rule_summary()
    rules_df.to_csv(out_dir / "fuzzy_association_rules.csv", index=False)
    far.classify_interactions(interactions_df).to_csv(
        out_dir / "fuzzy_association_rules_detail.csv", index=False
    )

    train_states, train_outcomes, _ = filter_frames_by_customers(
        states_df, outcomes_df, interactions_df, train_customer_ids
    )

    split_info = {
        "train_customer_ids": train_customer_ids,
        "test_customer_ids": test_customer_ids,
        "train_pct": cfg.train_pct,
        "test_pct": cfg.test_pct,
    }
    with open(out_dir / "train_test_split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    return AnalysisContext(
        states_df=states_df,
        outcomes_df=outcomes_df,
        interactions_df=interactions_df,
        meta=meta,
        train_customer_ids=train_customer_ids,
        test_customer_ids=test_customer_ids,
        state_features=state_features,
        reward_criteria=reward_criteria,
        topsis=topsis,
        topsis_results=topsis_results,
        topsis_score_lookup=topsis_score_lookup,
        recommended_lookup=recommended_lookup,
        top5_lookup=top5_lookup,
        far=far,
        train_states=train_states,
        train_outcomes=train_outcomes,
        prod_inv=prod_inv,
        cust_inv=cust_inv,
    )


def _empty_training_history() -> dict:
    return {
        "episode_reward": [],
        "loss": [],
        "epsilon": [],
        "train_eval_reward": [],
        "test_eval_reward": [],
    }


def _create_eval_agent(cfg: TrainConfig, n_products: int) -> DQNAgent:
    return DQNAgent(
        state_dim=len(cfg.state_features),
        n_actions=n_products,
        lr=cfg.lr,
        gamma=cfg.gamma,
        hidden_dim=cfg.hidden_dim,
        buffer_size=cfg.buffer_size,
    )


def _metrics_row(mode: str, train_m: dict, test_m: dict) -> dict:
    return {
        "mode": mode,
        "mode_label": INTEGRATION_MODE_LABELS.get(mode, mode),
        "train_reward_mean": train_m["reward_mean"],
        "train_reward_std": train_m.get("reward_std", 0.0),
        "test_reward_mean": test_m["reward_mean"],
        "test_reward_std": test_m.get("reward_std", 0.0),
        "train_test_reward_gap": float(train_m["reward_mean"] - test_m["reward_mean"]),
        "train_slate_hybrid_hit_rate": train_m.get("slate_hybrid_hit_rate", 0.0),
        "test_slate_hybrid_hit_rate": test_m.get("slate_hybrid_hit_rate", 0.0),
        "test_topsis_top5_hit_rate": test_m.get("topsis_top5_hit_rate", 0.0),
        "test_topsis_alignment": test_m.get("topsis_alignment", 0.0),
    }


def _build_mode_comparison_meta(df: pd.DataFrame) -> dict:
    proposed = "full_fusion"
    rank_primary = df.sort_values(
        ["test_reward_mean", "test_slate_hybrid_hit_rate"],
        ascending=[False, False],
    )["mode"].tolist()
    rank_reward = df.sort_values("test_reward_mean", ascending=False)["mode"].tolist()
    rank_hybrid = df.sort_values(
        "test_slate_hybrid_hit_rate", ascending=False
    )["mode"].tolist()
    rank_top5 = df.sort_values(
        ["test_topsis_top5_hit_rate", "test_reward_mean"],
        ascending=[False, False],
    )["mode"].tolist()
    best_primary = rank_primary[0] if rank_primary else None
    best_reward = rank_reward[0] if rank_reward else None
    best_hybrid = rank_hybrid[0] if rank_hybrid else None
    best_top5 = rank_top5[0] if rank_top5 else None
    rows = json.loads(df.to_json(orient="records"))
    return {
        "rows": rows,
        "rank_by_test_reward": rank_reward,
        "rank_by_test_hybrid": rank_hybrid,
        "rank_by_test_top5": rank_top5,
        "best_mode_reward": best_reward,
        "best_mode_hybrid": best_hybrid,
        "best_mode_top5": best_top5,
        "best_mode_primary": best_primary,
        "proposed_mode": proposed,
        "proposed_wins_reward": best_reward == proposed,
        "proposed_wins_hybrid": best_hybrid == proposed,
        "proposed_wins_top5": best_top5 == proposed,
        "proposed_wins_primary": best_primary == proposed,
        "ranking_note": "Primary: test_reward_mean; tie-break: test_slate_hybrid_hit_rate",
    }


def run_all_modes_comparison(
    cfg: TrainConfig,
    ctx: AnalysisContext,
    out_dir: Path,
    progress_callback=None,
) -> dict:
    """Train and evaluate each integration mode; export mode_comparison.csv/json."""
    modes = list(cfg.integration_modes)
    rows: list[dict] = []
    n_products = ctx.meta["n_products"]

    for i, mode in enumerate(modes):
        if progress_callback:
            progress_callback(f"Mode {i + 1}/{len(modes)}: {INTEGRATION_MODE_LABELS.get(mode, mode)}...")
        np.random.seed(cfg.seed)
        mode_cfg = replace(cfg, integration_mode=mode)
        mode_dir = out_dir / "modes" / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        if mode in NON_TRAINED_MODES:
            agent = _create_eval_agent(mode_cfg, n_products)
            train_hist = _empty_training_history()
            _training_history_df(train_hist).to_csv(
                mode_dir / "dqn_training_history.csv", index=False
            )
            pd.DataFrame().to_csv(mode_dir / "dqn_training_trajectory.csv", index=False)
        else:
            train_hist, agent, _traj = _train_agent(
                mode_cfg,
                ctx.train_states,
                ctx.train_outcomes,
                ctx.far,
                ctx.topsis,
                n_products,
                ctx.train_customer_ids,
                out_dir=mode_dir,
                show_progress=False,
                topsis_score_lookup=ctx.topsis_score_lookup,
                recommended_lookup=ctx.recommended_lookup,
                test_customer_ids=ctx.test_customer_ids,
                eval_states_df=ctx.states_df,
                eval_outcomes_df=ctx.outcomes_df,
                topsis_results=ctx.topsis_results,
            )

        train_m = evaluate_agent(
            mode_cfg,
            agent,
            ctx.states_df,
            ctx.outcomes_df,
            ctx.far,
            ctx.topsis,
            ctx.train_customer_ids,
            ctx.topsis_results,
            n_products,
            topsis_score_lookup=ctx.topsis_score_lookup,
            recommended_lookup=ctx.recommended_lookup,
        )
        test_m = evaluate_agent(
            mode_cfg,
            agent,
            ctx.states_df,
            ctx.outcomes_df,
            ctx.far,
            ctx.topsis,
            ctx.test_customer_ids,
            ctx.topsis_results,
            n_products,
            topsis_score_lookup=ctx.topsis_score_lookup,
            recommended_lookup=ctx.recommended_lookup,
        )
        rows.append(_metrics_row(mode, train_m, test_m))

        test_rows = evaluate_agent_steps(
            mode_cfg,
            agent,
            ctx.states_df,
            ctx.outcomes_df,
            ctx.far,
            ctx.topsis,
            ctx.test_customer_ids,
            ctx.topsis_results,
            n_products,
            "test",
            ctx.prod_inv,
            ctx.cust_inv,
        )
        pd.DataFrame(test_rows).to_csv(mode_dir / "dqn_test_results.csv", index=False)

    comp_df = pd.DataFrame(rows)
    comp_df["rank_test_reward"] = (
        comp_df["test_reward_mean"].rank(ascending=False, method="min").astype(int)
    )
    if "test_slate_hybrid_hit_rate" in comp_df.columns:
        comp_df["rank_test_hybrid"] = (
            comp_df["test_slate_hybrid_hit_rate"]
            .rank(ascending=False, method="min")
            .astype(int)
        )
    comp_df["rank_test_top5"] = (
        comp_df["test_topsis_top5_hit_rate"].rank(ascending=False, method="min").astype(int)
    )
    comp_df = comp_df.sort_values(
        ["test_reward_mean", "test_slate_hybrid_hit_rate"],
        ascending=[False, False],
    )
    comp_df.to_csv(out_dir / "mode_comparison.csv", index=False)

    comp_meta = _build_mode_comparison_meta(comp_df)
    with open(out_dir / "mode_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comp_meta, f, indent=2)

    topsis_q = compute_topsis_quality_metrics(ctx.topsis_results)
    summary = {
        "compare_all_modes": True,
        "n_customers": ctx.meta["n_customers"],
        "n_products": n_products,
        "n_train_customers": len(ctx.train_customer_ids),
        "n_test_customers": len(ctx.test_customer_ids),
        "n_fuzzy_rules": len(ctx.far.rules),
        "episodes": cfg.episodes,
        "eval_every": cfg.eval_every,
        "slate_size": cfg.slate_size,
        "slate_reward_mode": cfg.slate_reward_mode,
        "integration_mode": "full_fusion",
        "proposed_mode": "full_fusion",
        "best_mode_top5": comp_meta["best_mode_top5"],
        "best_mode_reward": comp_meta["best_mode_reward"],
        "best_mode_primary": comp_meta["best_mode_primary"],
        "proposed_wins_top5": comp_meta["proposed_wins_top5"],
        "proposed_wins_reward": comp_meta["proposed_wins_reward"],
        "proposed_wins_primary": comp_meta["proposed_wins_primary"],
        "train_reward_mean": comp_df.loc[comp_df["mode"] == "full_fusion", "train_reward_mean"].iloc[0]
        if "full_fusion" in comp_df["mode"].values
        else None,
        "test_reward_mean": comp_df.loc[comp_df["mode"] == "full_fusion", "test_reward_mean"].iloc[0]
        if "full_fusion" in comp_df["mode"].values
        else None,
        "test_topsis_top5_hit_rate": comp_df.loc[
            comp_df["mode"] == "full_fusion", "test_topsis_top5_hit_rate"
        ].iloc[0]
        if "full_fusion" in comp_df["mode"].values
        else None,
    }
    summary.update(topsis_q)
    with open(out_dir / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_full_analysis_on_frames(
    cfg: TrainConfig,
    states_df: pd.DataFrame,
    outcomes_df: pd.DataFrame,
    catalog: pd.DataFrame,
    interactions_df: pd.DataFrame,
    meta: dict,
    out_dir: Path,
    train_customer_ids: list[int] | None = None,
    test_customer_ids: list[int] | None = None,
    state_features: list[str] | None = None,
    reward_criteria: list[str] | None = None,
    fit_fuzzy_on_train_only: bool = True,
    progress_callback=None,
) -> dict:
    ctx = _prepare_analysis_context(
        cfg,
        states_df,
        outcomes_df,
        catalog,
        interactions_df,
        meta,
        out_dir,
        train_customer_ids=train_customer_ids,
        test_customer_ids=test_customer_ids,
        state_features=state_features,
        reward_criteria=reward_criteria,
        progress_callback=progress_callback,
    )

    if progress_callback:
        if cfg.integration_mode in NON_TRAINED_MODES:
            progress_callback(
                f"Evaluating {INTEGRATION_MODE_LABELS.get(cfg.integration_mode, cfg.integration_mode)} "
                f"(no training)..."
            )
        else:
            progress_callback(f"Training DQN on {len(ctx.train_customer_ids)} customers...")

    if cfg.integration_mode in NON_TRAINED_MODES:
        np.random.seed(cfg.seed)
        agent = _create_eval_agent(cfg, ctx.meta["n_products"])
        train_hist = _empty_training_history()
        _training_history_df(train_hist).to_csv(out_dir / "dqn_training_history.csv", index=False)
        pd.DataFrame().to_csv(out_dir / "dqn_training_trajectory.csv", index=False)
    else:
        train_hist, agent, _traj = _train_agent(
            cfg,
            ctx.train_states,
            ctx.train_outcomes,
            ctx.far,
            ctx.topsis,
            ctx.meta["n_products"],
            ctx.train_customer_ids,
            out_dir,
            show_progress=progress_callback is None,
            topsis_score_lookup=ctx.topsis_score_lookup,
            recommended_lookup=ctx.recommended_lookup,
            test_customer_ids=ctx.test_customer_ids,
            eval_states_df=ctx.states_df,
            eval_outcomes_df=ctx.outcomes_df,
            topsis_results=ctx.topsis_results,
        )

    if progress_callback:
        progress_callback(f"Validating on {len(ctx.test_customer_ids)} test customers...")

    test_metrics = evaluate_agent(
        cfg,
        agent,
        ctx.states_df,
        ctx.outcomes_df,
        ctx.far,
        ctx.topsis,
        ctx.test_customer_ids,
        ctx.topsis_results,
        ctx.meta["n_products"],
        topsis_score_lookup=ctx.topsis_score_lookup,
        recommended_lookup=ctx.recommended_lookup,
    )
    train_metrics = evaluate_agent(
        cfg,
        agent,
        ctx.states_df,
        ctx.outcomes_df,
        ctx.far,
        ctx.topsis,
        ctx.train_customer_ids,
        ctx.topsis_results,
        ctx.meta["n_products"],
        topsis_score_lookup=ctx.topsis_score_lookup,
        recommended_lookup=ctx.recommended_lookup,
    )

    train_rows = evaluate_agent_steps(
        cfg,
        agent,
        ctx.states_df,
        ctx.outcomes_df,
        ctx.far,
        ctx.topsis,
        ctx.train_customer_ids,
        ctx.topsis_results,
        ctx.meta["n_products"],
        "train",
        ctx.prod_inv,
        ctx.cust_inv,
    )
    test_rows = evaluate_agent_steps(
        cfg,
        agent,
        ctx.states_df,
        ctx.outcomes_df,
        ctx.far,
        ctx.topsis,
        ctx.test_customer_ids,
        ctx.topsis_results,
        ctx.meta["n_products"],
        "test",
        ctx.prod_inv,
        ctx.cust_inv,
    )
    dqn_rows = train_rows + test_rows
    pd.DataFrame(dqn_rows).to_csv(out_dir / "dqn_results.csv", index=False)
    pd.DataFrame(train_rows).to_csv(out_dir / "dqn_train_results.csv", index=False)
    pd.DataFrame(test_rows).to_csv(out_dir / "dqn_test_results.csv", index=False)

    _, qvalue_rows = _export_decisions(
        cfg,
        agent,
        ctx.states_df,
        ctx.outcomes_df,
        ctx.far,
        ctx.topsis,
        ctx.topsis_results,
        ctx.prod_inv,
        ctx.cust_inv,
    )
    pd.DataFrame(qvalue_rows).to_csv(out_dir / "dqn_q_values.csv", index=False)

    summary = {
        "compare_all_modes": False,
        "n_customers": ctx.meta["n_customers"],
        "n_products": ctx.meta["n_products"],
        "n_train_customers": len(ctx.train_customer_ids),
        "n_test_customers": len(ctx.test_customer_ids),
        "n_fuzzy_rules": len(ctx.far.rules),
        "train_reward_mean": train_metrics["reward_mean"],
        "train_reward_std": train_metrics["reward_std"],
        "test_reward_mean": test_metrics["reward_mean"],
        "test_reward_std": test_metrics["reward_std"],
        "test_topsis_alignment": test_metrics["topsis_alignment"],
        "state_features": ctx.state_features,
        "reward_criteria": ctx.reward_criteria,
        "episodes": cfg.episodes,
        "eval_every": cfg.eval_every,
        "integration_mode": cfg.integration_mode,
        "slate_size": cfg.slate_size,
        "slate_reward_mode": cfg.slate_reward_mode,
        "purchase_intention_high_threshold": cfg.purchase_intention_high_threshold,
        "test_topsis_top5_hit_rate": test_metrics.get("topsis_top5_hit_rate", 0.0),
        "test_slate_hybrid_hit_rate": test_metrics.get("slate_hybrid_hit_rate", 0.0),
        "train_slate_hybrid_hit_rate": train_metrics.get("slate_hybrid_hit_rate", 0.0),
    }
    summary.update(compute_topsis_quality_metrics(ctx.topsis_results))
    with open(out_dir / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def _export_decisions(cfg, agent, states_df, outcomes_df, far, topsis, topsis_results, prod_inv, cust_inv):
    from .pipeline import _export_dqn_decisions

    return _export_dqn_decisions(
        cfg, agent, states_df, outcomes_df, far, topsis, topsis_results, prod_inv, cust_inv,
        state_features=cfg.state_features,
    )


def run_from_csv_path(cfg: TrainConfig, out_dir: Path, progress_callback=None) -> dict:
    raw = pd.read_csv(cfg.resolved_data_path())
    states_df, outcomes_df, catalog, interactions_df, meta, train_ids, test_ids = (
        load_with_train_test_split(raw, cfg.train_pct, cfg.test_pct, cfg.seed)
    )
    meta["source"] = str(cfg.resolved_data_path())
    save_metaverse_artifacts(out_dir, states_df, outcomes_df, catalog, meta)
    return run_full_analysis_on_frames(
        cfg,
        states_df,
        outcomes_df,
        catalog,
        interactions_df,
        meta,
        out_dir,
        train_customer_ids=train_ids,
        test_customer_ids=test_ids,
        progress_callback=progress_callback,
    )
