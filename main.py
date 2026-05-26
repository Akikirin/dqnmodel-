"""
DQN + Fuzzy product recommendation — Metaverse dataset.

State:  eye_fixation, product_interaction, immersive_time, avatar_interaction
Action: product_id
Reward: Fuzzy TOPSIS over 5 criteria (synthesized from CSV metrics)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import DEFAULT_DATA_PATH, TrainConfig
from src.evaluate import run_evaluation
from src.report import write_report
from src.train import run_training


def main():
    parser = argparse.ArgumentParser(description="DQN + Fuzzy recommendation pipeline")
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(DEFAULT_DATA_PATH),
        help="Path to simulated_50_customers_full_data_v2.csv",
    )
    parser.add_argument("--episodes", type=int, default=120, help="Training episodes (up to 10000)")
    parser.add_argument("--max-steps", type=int, default=20, help="Steps per customer episode")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    cfg = TrainConfig(
        data_path=Path(args.data_path),
        episodes=args.episodes,
        max_steps=args.max_steps,
        seed=args.seed,
    )

    if not args.eval_only:
        out = run_training(cfg)
        print(f"Training complete. Outputs: {out}")

    if not args.train_only:
        figs = run_evaluation(cfg)
        report = write_report()
        print("Diagnostic figures:")
        for p in figs:
            print(f"  - {p}")
        print(f"Report: {report}")


if __name__ == "__main__":
    main()
