"""
Run full Metaverse analysis:
  Adaptive Fuzzy Classes -> FAR -> TOPSIS -> DQN
  Export: state, reward, Q-values, best action, all fuzzy/DQN results
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import DEFAULT_DATA_PATH, TrainConfig
from src.pipeline import run_full_analysis


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", type=str, default=str(DEFAULT_DATA_PATH))
    p.add_argument("--episodes", type=int, default=80, help="Training episodes (max 10000 in UI)")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = TrainConfig(
        data_path=Path(args.data_path),
        episodes=args.episodes,
        max_steps=args.max_steps,
        seed=args.seed,
        integration_modes=("full_fusion",),
    )
    run_full_analysis(cfg)


if __name__ == "__main__":
    main()
