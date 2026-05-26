"""Generate markdown diagnostic report from training outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import OUTPUT_DIR


MODE_LABELS = {
    "baseline_dqn": "Baseline DQN (MLP on psychological state)",
    "far_dqn": "Method 1: Fuzzy Association Rules + DQN",
    "topsis_reward": "Method 2: Fuzzy TOPSIS → DQN Reward",
    "full_fusion": "Method 3: DQN + FAR + Fuzzy TOPSIS",
}


def write_report(output_dir: Path | None = None) -> Path:
    output_dir = output_dir or OUTPUT_DIR
    summary_path = output_dir / "training_summary.json"
    lines = [
        "# DQN + Fuzzy Recommendation — Diagnostic Report",
        "",
        "## Problem formulation",
        "",
        "| Element | Implementation |",
        "|---------|----------------|",
        "| State | gaze_duration, interaction_time, immersion, avatar_interaction |",
        "| Action | product_id (next offer) |",
        "| Reward | Fuzzy TOPSIS closeness over 4 criteria (sense_satisfaction, visual_appeal, worker_knowledge benefits; accessibility_complexity cost) |",
        "",
        "## Integration results (last 20 episodes)",
        "",
    ]

    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        if "data_source" in summary:
            lines.extend(["", f"**Data:** `{summary['data_source']}`", ""])
            lines.append(
                f"Customers: {summary.get('n_customers')} | Products: {summary.get('n_products')}"
            )
            mode_stats = summary.get("modes", {})
        else:
            mode_stats = summary
        lines.extend(["", "| Mode | Mean reward | Std |", "|------|-------------|-----|"])
        for mode, stats in mode_stats.items():
            label = MODE_LABELS.get(mode, mode)
            lines.append(
                f"| {label} | {stats['final_reward_mean']:.4f} | {stats['final_reward_std']:.4f} |"
            )
    else:
        lines.append("_Run `python main.py` to generate training_summary.json._")

    rules_p = output_dir / "fuzzy_rules.csv"
    lines.extend(["", "## Sample fuzzy association rules", ""])
    if rules_p.exists():
        rules = pd.read_csv(rules_p).head(10)
        lines.append(rules.to_markdown(index=False))
    else:
        lines.append("_No rules file yet._")

    lines.extend(
        [
            "",
            "## Figures",
            "",
            "- `fig_training_curves.png` — reward, epsilon, loss",
            "- `fig_mode_comparison.png` — bar chart across modes",
            "- `fig_state_action_heatmap.png` — state vs optimal product",
            "- `fig_criteria_radar.png` — multi-criteria product profiles",
            "- `fig_fuzzy_membership.png` — fuzzy sets for TOPSIS",
            "- `fig_integration_architecture.png` — three-method overview",
            "",
        ]
    )

    out = output_dir / "DIAGNOSTIC_REPORT.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
