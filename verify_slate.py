"""Quick smoke test for slate + hybrid reward."""
import numpy as np
import pandas as pd

from src.config import TrainConfig
from src.dqn_agent import DQNAgent
from src.environment import RecommendationEnv
from src.integration import ActionSelector
from src.slate_reward import compute_slate_reward

cfg = TrainConfig(slate_size=5, slate_reward_mode="hybrid")
rows = []
for cid in range(2):
    for pid in range(8):
        rows.append(
            {
                "customer_id": cid,
                "product_id": pid,
                "sensory_satisfaction": np.random.rand(),
                "visual_appeal": np.random.rand(),
                "employee_knowledge": np.random.rand(),
                "operational_complexity": np.random.rand(),
                "purchase_intention": 0.8 if pid == 1 else 0.3,
            }
        )
outcomes = pd.DataFrame(rows)
states = pd.DataFrame(
    [{"customer_id": 0, "step": 0, "gaze_duration": 0.5, "interaction_time": 0.5, "immersion": 0.5, "avatar_interaction": 0.5}]
)
lookup = {(0, 1): 0.9, (0, 2): 0.7}
pi = {(0, 1): 0.8, (0, 2): 0.5}
r, info = compute_slate_reward(0, [1, 2, 3], lookup, pi, slate_reward_mode="hybrid", pi_threshold=0.66)
assert r == 0.9 and info["slate_hybrid_hit"]
print("hybrid reward OK:", r, info)

agent = DQNAgent(4, 8)
slate = agent.select_slate(np.zeros(4), 0.0, np.arange(8), k=5)
assert len(slate) == 5
print("select_slate OK:", slate)
