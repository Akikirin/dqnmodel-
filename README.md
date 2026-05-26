# DQN + Adaptive Fuzzy — Metaverse Product Recommendation

## Data

`c:\Users\lwong\Desktop\Metaverse Recommendation Model\DQNAgent_Model\data\simulated_50_customers_full_data_v2.csv`

| CSV | Model |
|-----|--------|
| eye_fixation_time | State (gaze) |
| product_interaction_time | State (interaction) |
| immersive_time | State (immersion) |
| avatar_interaction_time | State (avatar) |
| product_id | Action |
| sense_satisfaction, visual_appeal_score, worker_knowledge, accessibility_complexity, purchase_intention | Fuzzy TOPSIS criteria → **Reward** |

## Adaptive fuzzy classification

For **each parameter**, Low / Medium / High triangular membership functions are **fitted from data quantiles** (P10, P30, P50, P70, P90) — not fixed 0.33/0.66 cuts.

- **State parameters** → used by **Fuzzy Association Rules**
- **Criteria parameters** → used by **Fuzzy TOPSIS**

## Web interface (recommended)

```bat
launch_app.bat
```

Opens a Streamlit app with three tabs:

1. **Configuration & Run** — upload CSV, train/test %, 5-fold CV, epochs, select state/criteria parameters, run
2. **Charts & Graphs** — training curve, train vs test, TOPSIS, FAR, Q-values, adaptive fuzzy MFs
3. **Results Tables** — download FAR, TOPSIS, DQN outputs (state, reward, Q-values, best action)

## Run full analysis (CLI)

```bat
run_analysis.bat
```

or

```bash
python run_analysis.py --episodes 80 --max-steps 20
```

## Output files (`outputs/`)

| File | Content |
|------|---------|
| `adaptive_fuzzy_classes.csv` | Per-parameter fuzzy class definitions (MF a,b,c + percentiles) |
| `fuzzy_association_rules.csv` | Mined FAR rules (support, confidence, lift) |
| `fuzzy_association_rules_detail.csv` | Each row: state fuzzy classes + matched rules |
| `fuzzy_topsis_results.csv` | Each row: criteria, **fuzzy class per criterion**, TOPSIS score & rank |
| `fuzzy_topsis_best_per_step.csv` | Best product per customer-step by TOPSIS |
| `dqn_results.csv` | **State**, **Reward**, **best_action**, **best_q_value**, selected action, state fuzzy classes |
| `dqn_q_values.csv` | Full **Q-values** per (customer, step, product) |
| `combined_results.csv` | DQN + TOPSIS best merged |
| `dqn_training_history.csv` | Training curve |
| `analysis_summary.json` | Run metadata |

## Architecture

1. **Adaptive Fuzzy** — fit classes from data per parameter  
2. **FAR** — IF adaptive state pattern THEN product (high TOPSIS transactions)  
3. **TOPSIS** — multi-criteria closeness = reward  
4. **DQN + full fusion** — Q-values → FAR filter → TOPSIS pick action  
