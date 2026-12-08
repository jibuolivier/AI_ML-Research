# Applying Artificial Intelligence to Vaccine Cold-Chain Delivery: A Reinforcement Learning Comparison of DQN, REINFORCE and PPO

Supplementary code for the NUIST course report *General Introduction to Artificial Intelligence* (final exam, December 2026), Appendix A.

A robot in an 8 x 8 simulated cold-chain warehouse must pick up three vaccine boxes, avoid three moving obstacles and deliver the boxes to two health facilities within 200 steps. Three reinforcement-learning algorithms are trained on it: DQN, PPO (Stable-Baselines3) and REINFORCE (own PyTorch code). The analysis then shows that a high score does **not** prove the vaccines were delivered, because the reward function can be exploited.

- **Started:** 2026-12-06
- **Language:** Python 3.10 or newer (tested with 3.12)
- **Author:** JIBU Olivier

## Quick start

```bash
git clone https://github.com/jibuolivier/nuist-ai-rl-vaccine-cold-chain-delivery.git
cd nuist-ai-rl-vaccine-cold-chain-delivery
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell   (macOS/Linux: source .venv/bin/activate)
python -m pip install -r requirements.txt
python run_pipeline.py              # about one minute; opens Figure 4 when done
```

`python run_pipeline.py` recomputes every reference number of the report from the environment code and redraws the report figures. It does **not** retrain anything, so the result files behind the report tables are never changed.

## Pipeline

| # | Step name | Script | What it does | Output |
|---|---|---|---|---|
| 01 | `plots` | `scripts/01_plot_search_results.py` | Plots the hyperparameter search results | `results/plots/*_avg_reward_*.png`, `all_methods_reward_curves.png` |
| 02 | `tensorboard` | `scripts/02_extract_tensorboard_metrics.py` | Copies loss and entropy from TensorBoard logs into the per-episode CSVs (skipped if those logs are not on this computer) | `results/*_results.csv` (local only) |
| 03 | `bounds` | `scripts/03_compute_reward_bounds.py` | Random agent, fastest delivery (breadth-first search), reward bounds (dynamic programming) | `results/reward_bounds/*.csv` |
| 04 | `figures` | `scripts/04_plot_report_figures.py` | Report Figures 3, 4, 5 and 6 | `results/plots/fig0N_*.png` |
| 05 | `recheck` | `scripts/05_check_reward_hacking.py` | Retrains a best configuration with a new seed and replays it, under the original or corrected reward (report Section 5.8) | `results/reward_check/<algo>_seed<N>_<orig/fixed>[_long]/eval.json` |
| 06 | `gif` | `scripts/06_record_random_agent_gif.py` | Records a random agent until it makes a delivery | `results/random_agent_demo/*.gif` |
| – | `train_dqn` | `training/dqn_training.py` | DQN search: 10 random configurations, 100,000 steps each (hours) | `results/runs/<date_time>/results/dqn_experiments.csv` |
| – | `train_pg` | `training/pg_training.py` | PPO and REINFORCE searches (hours) | `results/runs/<date_time>/results/ppo_experiments.csv`, `reinforce_experiments.csv` |

Steps 01 to 04 are the default. The others run only when named.

```bash
python run_pipeline.py                         # steps 01-04, then show Figure 4
python run_pipeline.py bounds                  # one step
python run_pipeline.py bounds figures          # several steps
python run_pipeline.py from bounds             # from a step to the end of the default steps
python run_pipeline.py step                    # pause after each step
python run_pipeline.py recheck ppo 0 --fixed   # a step with its own options
python run_pipeline.py train_pg                # retrain PPO and REINFORCE into a new dated folder
python run_pipeline.py show                    # only open the figure
python run_pipeline.py list                    # list the steps
```

Add `noshow` to any command to skip opening the figure. Every run writes a log in `logs/`. Settings (step names, default steps, which figure to show) are in `config.yaml`.

The training scripts can still be run directly, as written in the report: `python training/dqn_training.py` and `python training/pg_training.py`. Run directly, they **overwrite** `results/*_experiments.csv`; through `run_pipeline.py` they write to `results/runs/` instead.

## Inputs and outputs

There is no input data: the warehouse is simulated by `environment/custom_env.py`.

| File | Contents | Used in the report |
|---|---|---|
| `results/dqn_experiments.csv` | 10 DQN configurations and their evaluation return | Tables 4 and 6, Figure 4 |
| `results/ppo_experiments.csv` | 10 PPO configurations and their evaluation return | Tables 4 and 5, Figures 4 and 5 |
| `results/reinforce_experiments.csv` | 10 REINFORCE configurations, mean return of the last 10 training episodes | Tables 4 and 7, Figure 4 |
| `results/reward_bounds/warehouse.reward_bounds.summary.csv` | Random agent, fastest delivery, reward bounds, discounted values | Sections 3.4 and 5.5 |
| `results/reward_bounds/warehouse.random_agent.returns.csv` | Return of each of the 1,000 random episodes | Section 5.1 |
| `results/reward_bounds/warehouse.fastest_vs_delaying.per_step.csv` | Per-step reward of the fastest and of the reward-maximising policy | Figure 6 |
| `results/reward_check/` | Seed reruns under the original and corrected reward | Section 5.8 |
| `results/plots/` | All figures | Figures 3 to 6 |

Reference numbers produced by step 03 (identical on every run, except the random agent, which uses a fixed seed):

| Quantity | Value |
|---|---:|
| Random agent, mean return (SD), 1,000 episodes | −77 (161), 0 completions |
| Fastest completion | 25 steps, return 1,740 |
| Highest return **without** completing the mission | 1,507 |
| Highest return overall (delaying policy, completes at step 200) | 2,792 |
| Discounted value, fastest vs delaying, γ = 0.98 | 1,111 vs 359 |
| Discounted value, fastest vs delaying, γ = 0.99 | 1,391 vs 772 |

## Environment

`environment/custom_env.py` (Gymnasium). Rendering: `environment/rendering.py` (Pygame).

- **Observation** (196 values): one-hot robot position (64), remaining boxes (64), health facilities (64), and load, steps remaining, boxes left, boxes delivered.
- **Actions** (6): north, south, east, west, pick up, drop.
- **Episode end:** all boxes delivered, or 200 steps.

| Event | Reward |
|---|---:|
| Every step | −0.05 |
| Move that reduces the distance to the nearest objective | +1 |
| Collision with an obstacle (move cancelled) | −10 |
| Invalid pick-up / invalid drop | −2 / −5 |
| Pick up 1st or 2nd box / last box | +50 / +80 |
| 1st / 2nd / last delivery | +100 / +120 / +300 |
| **Every step while exactly one box is left on the floor** | **+5** |
| All boxes delivered | +1,000 |
| Time-out with boxes not delivered | −20 |

## Reward hacking

Two terms of this reward can be exploited:

- The **+5 per step** while one box is left makes delay profitable: the return-maximising policy picks up two boxes, leaves the last one on the floor until the end, and scores 2,792 instead of 1,740 for the fastest delivery.
- The **+1 for moving closer** has no matching penalty for moving away, so stepping back and forth earns reward. 200 × (+1) − 200 × 0.05 − 20 = 170, the value most DQN and REINFORCE runs ended at.

Because a policy can earn up to 1,507 without ever completing the mission, only a return above 1,507 proves that all boxes were delivered. Discounting (γ = 0.98) is what made fast delivery worth more to the agents.

`scripts/05_check_reward_hacking.py` tests this directly. It retrains the best configuration with a chosen seed, replays the greedy policy, and counts boxes picked up and delivered, collisions, steps and completion. With `--fixed` it uses a corrected reward: potential-based shaping (Φ = minus the Manhattan distance to the nearest box, or to the nearest facility when carrying) and the +5 paid only once.

```bash
python run_pipeline.py recheck ppo 0                  # original reward, seed 0
python run_pipeline.py recheck dqn 1 --fixed          # corrected reward, seed 1
python run_pipeline.py recheck ppo 2 --fixed --long   # corrected reward, 3x training budget
python run_pipeline.py recheck ppo 0 --fixed --replay # watch a model trained earlier
```

## Other parts

- `main.py`: Pygame demo of a trained PPO agent. It expects `models/pg/ppo_final.zip`; the training scripts do not save models, so this file has to come from your own training run (models are not committed).
- `api/api.py`: FastAPI service for the CSV files and plots (`uvicorn api.api:app --reload`, then http://127.0.0.1:8000/docs).
- `web/webapp.py`: Streamlit dashboard that reads the API (`streamlit run web/webapp.py`; needs `pip install streamlit`).
- `archive/`: the first README and a TensorBoard tag-listing helper, kept for reference.

## Repository structure

```text
nuist-ai-rl-vaccine-cold-chain-delivery/
├── README.md
├── config.yaml              settings for run_pipeline.py
├── run_pipeline.py          single entry point
├── requirements.txt
├── environment/             custom_env.py, rendering.py
├── training/                dqn_training.py, pg_training.py
├── scripts/                 01_ ... 06_ numbered steps
├── results/
│   ├── *_experiments.csv    hyperparameter search results (report tables)
│   ├── reward_bounds/       step 03
│   ├── reward_check/        step 05
│   ├── plots/               figures
│   └── runs/                new training runs (not committed)
├── logs/                    one log per run (not committed)
├── main.py, api/, web/
└── archive/
```

## Limitations

- Each configuration of the search was trained once, with no fixed seed, so a rerun gives different numbers.
- The layout and obstacle path are the same in every episode, so the results say nothing about generalisation to new layouts.
- DQN was trained for 100,000 steps and PPO for 200,000, and REINFORCE was scored on its stochastic training episodes, so the comparison is not perfectly equal.

## Change log

| Date | Change |
|---|---|
| 2026-12-06 | First version: environment, training scripts, hyperparameter results, plots, API, dashboard. |
| 2026-12-08 | Repository renamed from AI_ML-Research to nuist-ai-rl-vaccine-cold-chain-delivery. Reorganised: `run_pipeline.py` and `config.yaml`; scripts numbered; added reward bounds (step 03), report figures (step 04) and the reward-hacking check (step 05); README rewritten; `requirements.txt` saved as UTF-8. Old names: `plot_results.py` → `01_plot_search_results.py`, `extract_tb_metrics.py` → `02_extract_tensorboard_metrics.py`, `random_agent_demo.py` → `06_record_random_agent_gif.py`, `reward_hacking_check.py` → `05_check_reward_hacking.py`. |

## Acknowledgement

Built with Gymnasium, Stable-Baselines3, PyTorch, Pygame, FastAPI, Streamlit, pandas and Matplotlib.
