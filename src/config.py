from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

DEFAULT_DATA_PATH = (
    PROJECT_ROOT.parent / "data" / "simulated_50_customers_full_data_v2.csv"
)

# CSV column names -> internal names
CSV_COLUMN_MAP = {
    "eye_fixation_time": "gaze_duration",
    "product_interaction_time": "interaction_time",
    "immersive_time": "immersion",
    "avatar_interaction_time": "avatar_interaction",
    "sense_satisfaction": "sensory_satisfaction",
    "visual_appeal_score": "visual_appeal",
    "worker_knowledge": "employee_knowledge",
    "accessibility_complexity": "operational_complexity",
    "purchase_intention": "purchase_intention",
}

# FAR: antecedents (from CSV) -> consequent
FAR_ANTECEDENT_FEATURES = [
    "gaze_duration",
    "interaction_time",
    "immersion",
    "avatar_interaction",
]

FAR_CONSEQUENT_FEATURE = "purchase_intention"

# Human-readable names matching the data file
FEATURE_DISPLAY_NAMES = {
    "gaze_duration": "eye_fixation_time",
    "interaction_time": "product_interaction_time",
    "immersion": "immersive_time",
    "avatar_interaction": "avatar_interaction_time",
    "purchase_intention": "purchase_intention",
    "sensory_satisfaction": "sense_satisfaction",
    "visual_appeal": "visual_appeal_score",
    "employee_knowledge": "worker_knowledge",
    "operational_complexity": "accessibility_complexity",
}

STATE_FEATURES = list(FAR_ANTECEDENT_FEATURES)

# Fuzzy TOPSIS + DQN reward (CSV): three benefits + one cost
# sense_satisfaction, visual_appeal_score, worker_knowledge → maximize;
# accessibility_complexity → minimize (internal: operational_complexity)
TOPSIS_CRITERIA = [
    "sensory_satisfaction",
    "visual_appeal",
    "employee_knowledge",
    "operational_complexity",
]

# Outcomes loaded from CSV (includes FAR consequent)
ALL_OUTCOME_FEATURES = [
    "sensory_satisfaction",
    "visual_appeal",
    "employee_knowledge",
    "operational_complexity",
    "purchase_intention",
]

REWARD_CRITERIA = list(TOPSIS_CRITERIA)

COST_CRITERIA = {"operational_complexity"}

FAR_CONSEQUENT_COL = "purchase_intention"

SLATE_REWARD_MODES = ("hybrid", "binary_h", "topsis_mean")

# Columns clipped to >= 0 before normalization
NON_NEGATIVE_COLUMNS = list(
    dict.fromkeys(STATE_FEATURES + ALL_OUTCOME_FEATURES)
)


def criterion_display_name(name: str) -> str:
    return FEATURE_DISPLAY_NAMES.get(name, name)


INTEGRATION_MODE_LABELS = {
    "random_recommend": "Random recommend (lower bound)",
    "baseline_dqn": "Baseline DQN",
    "far_dqn": "Fuzzy rules + DQN",
    "topsis_reward": "TOPSIS reward + DQN",
    "full_fusion": "Full fusion (DQN + FAR + TOPSIS)",
    "topsis_recommend": "TOPSIS recommend product (greedy)",
}

# Modes evaluated without DQN training (benchmark baselines).
NON_TRAINED_MODES = frozenset({"random_recommend"})

# Default ablation + lower bound for compare-all runs.
DEFAULT_COMPARE_MODES = (
    "random_recommend",
    "baseline_dqn",
    "far_dqn",
    "topsis_reward",
    "full_fusion",
)


@dataclass
class TrainConfig:
    data_path: Path | None = None
    n_products: int | None = None
    n_customers: int | None = None
    episodes: int = 120
    max_steps: int = 20
    batch_size: int = 64
    gamma: float = 0.95
    lr: float = 1e-3
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    buffer_size: int = 10000
    target_update: int = 10
    hidden_dim: int = 128
    seed: int = 42
    train_pct: float = 80.0
    test_pct: float = 20.0
    use_kfold: bool = False
    n_folds: int = 5
    far_min_support: float = 0.04
    far_min_confidence: float = 0.85
    integration_mode: str = "full_fusion"
    compare_all_modes: bool = False
    slate_size: int = 5
    slate_reward_mode: str = "hybrid"
    purchase_intention_high_threshold: float = 0.66
    eval_every: int = 10
    state_features: list[str] = field(default_factory=lambda: list(STATE_FEATURES))
    reward_criteria: list[str] = field(default_factory=lambda: list(TOPSIS_CRITERIA))
    integration_modes: tuple = field(default_factory=lambda: DEFAULT_COMPARE_MODES)

    def resolved_data_path(self) -> Path:
        return Path(self.data_path or DEFAULT_DATA_PATH)

    def slate_env_kwargs(self) -> dict:
        return {
            "slate_size": self.slate_size,
            "slate_reward_mode": self.slate_reward_mode,
            "purchase_intention_high_threshold": self.purchase_intention_high_threshold,
        }
