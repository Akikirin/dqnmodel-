"""Diagnostics and publication-style plots for DQN + Fuzzy integration."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec

from .config import OUTPUT_DIR, REWARD_CRITERIA, STATE_FEATURES, TrainConfig
from .data import load_dataset
from .fuzzy_topsis import FuzzyTOPSIS, fuzzify_criterion


def _load_or_generate(output_dir: Path, cfg: TrainConfig):
    states_p = output_dir / "states.csv"
    outcomes_p = output_dir / "outcomes.csv"
    if states_p.exists() and outcomes_p.exists():
        states_df = pd.read_csv(states_p)
        outcomes_df = pd.read_csv(outcomes_p)
        catalog = pd.read_csv(output_dir / "products.csv")
    else:
        states_df, outcomes_df, catalog, _, _ = load_dataset(cfg)
    return states_df, outcomes_df, catalog


def plot_training_curves(output_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("DQN + Fuzzy Integration — Training Diagnostics", fontsize=14)

    modes = []
    for p in sorted(output_dir.glob("train_*.csv")):
        mode = p.stem.replace("train_", "")
        modes.append(mode)
        df = pd.read_csv(p)
        window = min(15, len(df))
        smooth = df["episode_reward"].rolling(window, min_periods=1).mean()

        axes[0, 0].plot(smooth, label=mode)
        axes[0, 1].plot(df["epsilon"], label=mode, alpha=0.7)
        if "loss" in df.columns:
            axes[1, 0].plot(df["loss"].rolling(window, min_periods=1).mean(), label=mode)
        axes[1, 1].hist(df["episode_reward"], bins=20, alpha=0.5, label=mode)

    axes[0, 0].set_title("Episode Reward (smoothed)")
    axes[0, 0].set_xlabel("Episode")
    axes[0, 0].set_ylabel("Cumulative TOPSIS reward")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_title("Exploration rate ε")
    axes[0, 1].set_xlabel("Episode")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_title("TD Loss (smoothed)")
    axes[1, 0].set_xlabel("Episode")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_title("Reward Distribution")
    axes[1, 1].set_xlabel("Episode reward")
    axes[1, 1].legend(fontsize=8)

    out = output_dir / "fig_training_curves.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_mode_comparison(output_dir: Path) -> Path:
    summary_path = output_dir / "training_summary.json"
    if not summary_path.exists():
        return output_dir / "fig_mode_comparison.png"

    with open(summary_path) as f:
        summary = json.load(f)

    mode_stats = summary.get("modes", summary)
    modes = list(mode_stats.keys())
    means = [mode_stats[m]["final_reward_mean"] for m in modes]
    stds = [mode_stats[m]["final_reward_std"] for m in modes]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(modes))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=sns.color_palette("husl", len(modes)))
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "Baseline DQN",
            "FAR + DQN",
            "TOPSIS Reward",
            "Full Fusion",
        ][: len(modes)],
        rotation=15,
        ha="right",
    )
    ax.set_ylabel("Mean episode reward (last 20 eps)")
    ax.set_title("Integration Mode Comparison")
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{m:.2f}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    out = output_dir / "fig_mode_comparison.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_state_action_heatmap(states_df: pd.DataFrame, outcomes_df: pd.DataFrame, output_dir: Path) -> Path:
    topsis = FuzzyTOPSIS()
    scores = []
    for _, row in outcomes_df.iterrows():
        crit = row[REWARD_CRITERIA].values.astype(float)
        scores.append(topsis.score(crit))
    outcomes_df = outcomes_df.copy()
    outcomes_df["topsis_score"] = scores
    if "step" in outcomes_df.columns:
        best = outcomes_df.loc[outcomes_df.groupby(["customer_id", "step"])["topsis_score"].idxmax()]
    else:
        best = outcomes_df.loc[outcomes_df.groupby("customer_id")["topsis_score"].idxmax()]

    if "step" in best.columns and "step" in states_df.columns:
        merged = best.merge(states_df, on=["customer_id", "step"])
    else:
        merged = best.merge(
            states_df.groupby("customer_id", as_index=False)[STATE_FEATURES].mean(),
            on="customer_id",
        )
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    fig.suptitle("Psychological State vs. Optimal Product (TOPSIS)", fontsize=13)

    for ax, feat in zip(axes.flat, STATE_FEATURES):
        hb = ax.hexbin(merged[feat], merged["product_id"], gridsize=20, cmap="YlOrRd")
        ax.set_xlabel(feat.replace("_", " ").title())
        ax.set_ylabel("Best product_id")
        plt.colorbar(hb, ax=ax, label="count")

    out = output_dir / "fig_state_action_heatmap.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_criteria_radar(output_dir: Path, outcomes_df: pd.DataFrame) -> Path:
    topsis = FuzzyTOPSIS()
    sample = outcomes_df.sample(min(80, len(outcomes_df)), random_state=42)
    grouped = sample.groupby("product_id")[REWARD_CRITERIA].mean()

    angles = np.linspace(0, 2 * np.pi, len(REWARD_CRITERIA), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, polar=True)
    for pid in grouped.index[:6]:
        vals = grouped.loc[pid].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, label=f"Product {pid}")
        ax.fill(angles, vals, alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([c.replace("_", "\n") for c in REWARD_CRITERIA], fontsize=8)
    ax.set_title("Multi-Criteria Profile by Product (Fuzzy TOPSIS inputs)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0), fontsize=8)

    out = output_dir / "fig_criteria_radar.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_fuzzy_membership(output_dir: Path) -> Path:
    x = np.linspace(0, 1, 100)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    fig.suptitle("Fuzzy Membership Functions (TOPSIS preprocessing)", fontsize=13)

    for ax, val in zip(axes.flat[:5], [0.2, 0.4, 0.5, 0.7, 0.9]):
        lows, meds, highs = [], [], []
        for v in x:
            m = fuzzify_criterion(v)
            lows.append(m["low"])
            meds.append(m["medium"])
            highs.append(m["high"])
        ax.plot(x, lows, label="low")
        ax.plot(x, meds, label="medium")
        ax.plot(x, highs, label="high")
        ax.axvline(val, color="gray", linestyle="--", alpha=0.6)
        ax.set_title(f"Example value = {val}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)

    axes[1, 2].axis("off")
    axes[0, 0].legend(loc="upper left", fontsize=8)

    out = output_dir / "fig_fuzzy_membership.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_integration_flowchart(output_dir: Path) -> Path:
    fig = plt.figure(figsize=(14, 6))
    gs = GridSpec(1, 3, figure=fig)

    panels = [
        (
            "1. FAR + DQN\n(State / Action)",
            [
                "State: gaze, interaction,\nimmersion, avatar",
                "FAR mines expert rules",
                "Restrict action space",
                "DQN explores safely",
            ],
        ),
        (
            "2. Fuzzy TOPSIS → Reward",
            [
                "5 criteria fused",
                "Closeness coefficient",
                "= DQN reward signal",
                "Multi-objective balance",
            ],
        ),
        (
            "3. Full Fusion",
            [
                "A: DQN Q-values",
                "B: FAR filter",
                "C: TOPSIS rank",
                "Execute best action",
            ],
        ),
    ]

    for i, (title, steps) in enumerate(panels):
        ax = fig.add_subplot(gs[i])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.text(5, 9.2, title, ha="center", fontsize=11, fontweight="bold")
        for j, s in enumerate(steps):
            y = 7 - j * 1.8
            ax.add_patch(plt.Rectangle((1.5, y - 0.6), 7, 1.2, fill=True, facecolor="#e8f4fc", edgecolor="#2c7bb6"))
            ax.text(5, y, s, ha="center", va="center", fontsize=9)

    fig.suptitle("Three Mainstream DQN + Fuzzy Integration Methods", fontsize=14, y=1.02)
    out = output_dir / "fig_integration_architecture.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


def run_evaluation(cfg: TrainConfig | None = None) -> list[Path]:
    cfg = cfg or TrainConfig()
    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    states_df, outcomes_df, _ = _load_or_generate(output_dir, cfg)
    paths = [
        plot_training_curves(output_dir),
        plot_mode_comparison(output_dir),
        plot_state_action_heatmap(states_df, outcomes_df, output_dir),
        plot_criteria_radar(output_dir, outcomes_df),
        plot_fuzzy_membership(output_dir),
        plot_integration_flowchart(output_dir),
    ]
    return [p for p in paths if p.exists()]
