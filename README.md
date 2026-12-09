# Vaccine Cold-Chain Reinforcement Learning Project

**An experimental study comparing DQN, PPO, and REINFORCE agents in a custom vaccine warehouse environment.**

This repository implements and evaluates reinforcement-learning (RL) agents that control a 2D robot in an 8 x 8 warehouse. The robot must collect three vaccine boxes, avoid dynamic obstacles, and deliver the vaccines to one of two health-facility locations. It includes a Gymnasium environment, Pygame rendering, hyperparameter experiments, TensorBoard logging, result plots, a FastAPI results service, and a Streamlit dashboard.

---

## Table of Contents

- [Research Objective](#research-objective)
- [Project Highlights](#project-highlights)
- [Environment](#environment)
- [Algorithms and Experiments](#algorithms-and-experiments)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Experimental Results](#experimental-results)
- [Reward Hacking Check](#reward-hacking-check)
- [Supplementary Figures](#supplementary-figures-not-in-the-report)
- [API and Dashboard](#api-and-dashboard)
- [Reproducibility and Limitations](#reproducibility-and-limitations)
- [Troubleshooting](#troubleshooting)
- [Report](#report)

---

## Research Objective

The project investigates whether deep RL can learn a reliable vaccine-picking and delivery policy in a partially dynamic warehouse. The agent must:

1. Navigate between the robot's starting position and three vaccine boxes.
2. Avoid three moving obstacles.
3. Pick up vaccines while respecting inventory capacity.
4. Transport vaccines to a target health-facility location.
5. Complete all required deliveries within 200 environment steps.

The work compares value-based and policy-gradient approaches rather than treating the result of a single training run as proof of superiority.

---

## Project Highlights

- Custom **Gymnasium** environment with a discrete six-action interface.
- **2D Pygame** rendering for human-viewable and RGB-array modes.
- Value-based **DQN** and policy-gradient **PPO/REINFORCE** implementations.
- Randomized hyperparameter searches across 10 configurations per algorithm.
- CSV summaries of experiment-level average rewards and per-episode metrics.
- TensorBoard integration and ready-made visualization scripts.
- FastAPI endpoints for experiment CSVs and result images.
- Streamlit dashboard for browsing algorithm experiments and plots.

---

## Environment

The environment is implemented in [`environment/custom_env.py`](environment/custom_env.py).

### State

The observation is a normalized vector of length 196:

- 64 values encode the robot position.
- 64 values encode vaccine-box positions.
- 64 values encode health-facility positions.
- 4 scalar values encode carrying inventory, remaining steps, remaining vaccines, and deliveries.

### Actions

| Action ID | Meaning |
|---:|---|
| 0 | Move north |
| 1 | Move south |
| 2 | Move east |
| 3 | Move west |
| 4 | Pick up a vaccine |
| 5 | Deliver a vaccine |

### Reward Structure (report Table 2)

| Event | Reward |
|---|---:|
| Each step | -0.05 |
| Move closer to the nearest objective | +1.0 |
| Collision with an obstacle | -10.0 |
| Invalid pickup | -2.0 |
| Invalid drop | -5.0 |
| Pick up the first or second box | +50.0 |
| Pick up the final box | +80.0 |
| First delivery | +100.0 |
| Second delivery | +120.0 |
| Final delivery | +300.0 |
| Every step while exactly one box is left to pick up | +5.0 |
| Complete all deliveries | +1,000.0 |
| Timeout with unfinished work | -20.0 |

The episode terminates after all three deliveries or when 200 steps are reached.

**Figure 3.** Layout of the warehouse at the start of every episode.

![Figure 3. Warehouse layout](results/plots/fig03_warehouse_layout.png)

Animation of the Pygame rendering (random actions):

![Robot in the warehouse, random actions](results/random_agent_demo/random_agent_episode_6_with_delivery.gif)

---

## Algorithms and Experiments

### DQN

[`training/dqn_training.py`](training/dqn_training.py) uses Stable-Baselines3 DQN with a 256-neuron, two-hidden-layer MLP policy. The script:

- Trains for 100,000 timesteps per sampled configuration.
- Explores learning rate, replay buffer, batch size, target update, discount factor, and exploration settings.
- Records experiment averages in `results/dqn_experiments.csv`.
- Uses 4-vectorized training environments.

### PPO

[`training/pg_training.py`](training/pg_training.py) trains Stable-Baselines3 PPO with the same MLP architecture. The search covers:

- Learning rate
- Rollout length
- Batch size
- Epoch count
- Discount factor
- GAE lambda
- PPO clipping range
- Entropy coefficient

PPO is trained for 200,000 timesteps per sampled configuration.

### REINFORCE

The policy-gradient script also provides a custom PyTorch REINFORCE implementation. It samples actions from a categorical policy, calculates discounted returns, normalizes those returns, and updates a two-layer policy network.

The searches in this repository are intentionally bounded: the scripts randomly select 10 parameter combinations from their larger parameter grids.

### Configuration of the three agents (report Table 3)

All three use an MLP with two hidden layers of 256 ReLU units.

| | DQN | REINFORCE | PPO |
|---|---|---|---|
| Family | Value-based, off-policy | Policy gradient, on-policy | Actor-critic, on-policy |
| Library | Stable-Baselines3 | Own PyTorch code | Stable-Baselines3 |
| Variance control | Replay buffer, target network | Return standardisation | Value baseline, GAE, clipping |
| Exploration | ε-greedy (decaying) | Stochastic policy | Stochastic policy + entropy bonus |
| Training budget | 100,000 steps | 1,000–3,000 episodes | 200,000 steps |
| Parallel environments | 4 | 1 | 4 |

---

## Repository Structure

```text
.
|-- main.py                         # Interactive trained-model demo
|-- run_pipeline.py                 # Runs the analysis steps in order (see Running the Project)
|-- config.yaml                     # Step names and settings for run_pipeline.py
|-- environment/
|   |-- custom_env.py               # Gymnasium warehouse environment
|   `-- rendering.py                # Pygame rendering
|-- training/
|   |-- dqn_training.py             # DQN hyperparameter experiments
|   `-- pg_training.py              # PPO and REINFORCE experiments
|-- scripts/
|   |-- 01_plot_search_results.py          # Reward, loss, entropy, and comparison plots
|   |-- 02_extract_tensorboard_metrics.py  # Extract TensorBoard metrics
|   |-- 03_compute_reward_bounds.py        # Random agent, fastest delivery, reward bounds
|   |-- 04_plot_report_figures.py          # Report Figures 3 to 6
|   |-- 05_check_reward_hacking.py         # Seed reruns under the original and corrected reward
|   |-- 06_record_random_agent_gif.py      # Random-agent GIF generation
|   `-- 07_summarise_seed_runs.py          # Table 8: summary of the seed reruns
|-- results/
|   |-- *_experiments.csv           # Hyperparameter experiment summaries
|   |-- *_results.csv               # Per-episode metrics, if available
|   |-- reward_bounds/              # Output of step 03
|   |-- reward_check/               # Output of step 05
|   `-- plots/                      # Generated PNG visualizations
|-- api/api.py                      # FastAPI result service
|-- web/webapp.py                   # Streamlit dashboard
`-- requirements.txt                # Recorded Python environment
```

---

## Installation

Python 3.10 or newer is recommended. The experiments are GPU-optional because training can run on CPU, although GPU acceleration depends on the PyTorch installation.

### Windows

```powershell
git clone https://github.com/jibuolivier/NUIST-AI-rl-vaccine-cold-chain-delivery.git
cd NUIST-AI-rl-vaccine-cold-chain-delivery

python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS or Linux

```bash
git clone https://github.com/jibuolivier/NUIST-AI-rl-vaccine-cold-chain-delivery.git
cd NUIST-AI-rl-vaccine-cold-chain-delivery

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The recorded requirements include the core RL, plotting, API, and Pygame dependencies. Streamlit and imageio may require separate installation if they are not already available:

```bash
python -m pip install streamlit imageio
```

Run commands from the repository root so relative paths resolve correctly.

---

## Running the Project

### Run the whole analysis with one command

```bash
python run_pipeline.py
```

This runs steps 01 to 04 (plots, TensorBoard metrics, reward bounds, report figures) in about one minute and opens Figure 5 of the report. It does not retrain anything. Other options: `python run_pipeline.py list` shows the steps, `python run_pipeline.py bounds` runs one step, and `python run_pipeline.py step` pauses after each step. Every run writes a log in `logs/`.


### Train DQN

```bash
python training/dqn_training.py
```

### Train PPO and REINFORCE

```bash
python training/pg_training.py
```

### Generate plots

```bash
python scripts/01_plot_search_results.py
```

Generated images are written to `results/plots/`.

### Generate a random-agent demo

```bash
python scripts/06_record_random_agent_gif.py
```

This creates a GIF in `results/random_agent_demo/`.

### Run the trained-model demo

```bash
python main.py
```

The demo menu expects a PPO model at `./models/pg/ppo_final.zip` and optional DQN model at `./models/dqn/final_model.zip`. The model directories are not present in every checkout, so train and save/export compatible model artifacts before using the demo.

---

## Experimental Results

The committed CSV files contain 10 randomly sampled configurations for each algorithm.

| Algorithm | Highest recorded average reward | Best recorded configuration |
|---|---:|---|
| PPO | 1786.45 | `lr=3e-4, n_steps=2048, batch=64, epochs=5, gamma=0.98, GAE=0.9, clip=0.3, entropy=0.01` |
| DQN | 1215.9998 | `lr=3e-4, buffer=200000, learning_starts=1000, batch=128, tau=0.9, gamma=0.98, train_freq=8, gradient_steps=8, target_update=500, exploration_final_eps=0.01` |
| REINFORCE | 170.30 | `lr=1e-3, gamma=0.99, episodes=2000` |

PPO therefore has the highest recorded result in the provided experiment summary, followed by DQN and REINFORCE.

The corresponding plots are available in [`results/plots`](results/plots), including:

- `all_methods_reward_curves.png`
- `best_avg_reward_comparison.png`
- `dqn_avg_reward_vs_learning_rate.png`
- `ppo_avg_reward_vs_learning_rate.png`
- `reinforce_avg_reward_vs_learning_rate.png`
- Per-method convergence, entropy, and objective curves

### Interpretation

These values should be interpreted as experiment summaries rather than a statistically rigorous benchmark:

- The CSV data represents the repository's sampled runs, not repeated statistical trials.
- Random seeds, exact hardware, and all rollout-level statistics are not recorded for every experiment.
- PPO's 1786.45 reward is not directly comparable to a success rate unless deliveries and episode length are reported in the same evaluation protocol.
- The reported DQN result includes one run substantially better than its other sampled runs, which makes repeated trials important.

For an A-grade or publication-quality evaluation, rerun each configuration with multiple seeds and report mean reward, standard deviation, minimum/maximum reward, success rate, and average delivered vaccines.

### Training logs (report Figure 4)

**Figure 4.** Training logs: (a) DQN loss, (b) PPO loss, (c) PPO entropy loss (minus the entropy), (d) REINFORCE entropy across all logged runs.

| (a) DQN loss | (b) PPO loss |
|---|---|
| ![DQN loss](results/plots/dqn_objective_curve.png) | ![PPO loss](results/plots/ppo_loss_curve.png) |
| **(c) PPO entropy loss** | **(d) REINFORCE entropy** |
| ![PPO entropy loss](results/plots/ppo_entropy_curve.png) | ![REINFORCE entropy](results/plots/reinforce_entropy_curve.png) |

### Results in the report

**Table 4.** Summary of results over ten configurations per algorithm.

| Algorithm | Runs > 1,507 (certain completion) | Runs > 1,000 | Best return | Median return |
|---|---|---|---:|---:|
| PPO | 2 / 10 | 6 / 10 | 1,786 | 1,308 |
| DQN | 0 / 10 | 1 / 10 | 1,216 | 170 |
| REINFORCE | 0 / 10 | 0 / 10 | 170.3 | 155 |

Reference values: random agent −77 (SD 161); fastest completion 1,740; maximum without completion 1,507; maximum possible 2,792.

**Figure 5.** Final return of all thirty runs (dots) with medians (bars) and the computed reference levels.

![Figure 5. All thirty runs and reference levels](results/plots/fig04_return_vs_reference_levels.png)

**Table 5.** PPO hyperparameter runs (best configuration in bold).

| # | LR | n_steps | Batch | Epochs | γ | λ | Clip | Entropy | Return |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.0003 | 1,024 | 32 | 10 | 0.99 | 0.95 | 0.3 | 0.02 | −531.0 |
| 2 | 0.0001 | 2,048 | 32 | 10 | 0.98 | 0.95 | 0.2 | 0.01 | 1,344.0 |
| 3 | 0.0001 | 1,024 | 64 | 5 | 0.98 | 0.9 | 0.3 | 0.01 | −363.0 |
| 4 | 0.0001 | 2,048 | 32 | 10 | 0.98 | 0.9 | 0.2 | 0.01 | 1,335.0 |
| 5 | **0.0003** | **2,048** | **64** | **5** | **0.98** | **0.9** | **0.3** | **0.01** | **1,786.5** |
| 6 | 0.0003 | 2,048 | 64 | 5 | 0.98 | 0.9 | 0.3 | 0.02 | 1,781.5 |
| 7 | 0.0001 | 2,048 | 32 | 10 | 0.98 | 0.9 | 0.2 | 0.02 | 1,342.0 |
| 8 | 0.0001 | 2,048 | 64 | 10 | 0.98 | 0.95 | 0.2 | 0.02 | −363.0 |
| 9 | 0.0001 | 1,024 | 64 | 5 | 0.99 | 0.9 | 0.3 | 0.01 | 167.0 |
| 10 | 0.0001 | 1,024 | 64 | 10 | 0.99 | 0.9 | 0.3 | 0.02 | 1,281.0 |

**Figure 6.** PPO return by rollout length; the shaded zone can only be reached by completing the mission.

![Figure 6. PPO return by rollout length](results/plots/fig05_ppo_return_by_rollout_length.png)

**Table 6.** DQN hyperparameter runs (best configuration in bold).

| # | LR | Buffer | Start | Batch | τ | γ | Train freq. | Grad. steps | Target upd. | Expl. frac. | Final ε | Return |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.0003 | 200,000 | 1,000 | 64 | 0.9 | 0.99 | 16 | 8 | 1,000 | 0.4 | 0.01 | 170.0 |
| 2 | 0.0001 | 200,000 | 1,000 | 64 | 1 | 0.98 | 8 | 4 | 1,000 | 0.3 | 0.05 | 170.0 |
| 3 | 0.0001 | 100,000 | 1,000 | 128 | 0.9 | 0.99 | 16 | 4 | 1,000 | 0.3 | 0.05 | 169.0 |
| 4 | 0.0003 | 200,000 | 1,000 | 64 | 0.9 | 0.98 | 8 | 4 | 1,000 | 0.3 | 0.01 | 170.0 |
| 5 | **0.0003** | **200,000** | **1,000** | **128** | **0.9** | **0.98** | **8** | **8** | **500** | **0.4** | **0.01** | **1,216.0** |
| 6 | 0.0003 | 100,000 | 5,000 | 128 | 1 | 0.99 | 16 | 8 | 500 | 0.4 | 0.05 | 170.0 |
| 7 | 0.0001 | 200,000 | 1,000 | 64 | 0.9 | 0.98 | 8 | 4 | 1,000 | 0.4 | 0.01 | 170.0 |
| 8 | 0.0001 | 100,000 | 5,000 | 128 | 0.9 | 0.98 | 16 | 8 | 1,000 | 0.3 | 0.05 | 170.0 |
| 9 | 0.0001 | 200,000 | 1,000 | 64 | 1 | 0.98 | 16 | 8 | 500 | 0.4 | 0.05 | 170.0 |
| 10 | 0.0003 | 100,000 | 5,000 | 128 | 1 | 0.99 | 16 | 4 | 1,000 | 0.4 | 0.05 | 170.0 |

**Table 7.** REINFORCE runs (best configuration in bold).

| # | Learning rate | γ | Episodes | Mean return (last 10 episodes) |
|---|---|---|---|---|
| 1 | 0.001 | 0.99 | 3,000 | 170.0 |
| 2 | 0.0005 | 0.98 | 1,000 | 114.8 |
| 3 | 0.001 | 0.98 | 3,000 | 170.0 |
| 4 | 0.001 | 0.98 | 1,000 | 128.1 |
| 5 | **0.001** | **0.99** | **2,000** | **170.3** |
| 6 | 0.0005 | 0.98 | 2,000 | 169.7 |
| 7 | 0.0005 | 0.99 | 2,000 | 140.6 |
| 8 | 0.0005 | 0.99 | 1,000 | 28.0 |
| 9 | 0.001 | 0.98 | 2,000 | 169.7 |
| 10 | 0.0005 | 0.98 | 3,000 | 130.5 |

---

**Figure 7.** REINFORCE training reward per episode, all logged runs in sequence.

![Figure 7. REINFORCE training reward](results/plots/reinforce_convergence_plot.png)

## Reward Hacking Check

Two reward terms can be exploited. The +5 paid on every step while one box is left makes delay profitable, and the +1 for moving closer has no penalty for moving away, so stepping back and forth earns reward (200 x 1 - 200 x 0.05 - 20 = 170, the value most DQN and REINFORCE runs reached).

`scripts/03_compute_reward_bounds.py` computes reference levels directly from the environment:

| Quantity | Value |
|---|---:|
| Random agent, mean return (1,000 episodes) | -77 |
| Fastest completion | 25 steps, return 1,740 |
| Highest return without completing the mission | 1,507 |
| Highest return overall (completes at step 200) | 2,792 |

**Figure 8.** Cumulative return of the fastest delivery versus the reward-maximising (delaying) policy.

![Figure 8. Fastest vs delaying policy](results/plots/fig06_fastest_vs_delaying_return.png)

Only a return above 1,507 proves that all boxes were delivered. `scripts/05_check_reward_hacking.py` retrains a best configuration with a new seed and replays it, under the original reward or a corrected one (`--fixed`), for example `python run_pipeline.py recheck ppo 0 --fixed`.

**Table 8.** Best configurations retrained with three seeds (original reward), from `results/reward_check/seed_summary.csv`.

| Algorithm | Seeds | Return (mean ± SD) | Missions completed | Boxes delivered (mean) |
|---|---|---:|---|---:|
| PPO | 0, 1, 2 | 1,284.7 ± 94.2 | 0 / 3 | 2 |
| DQN | 0, 1, 2 | 201.7 ± 27.4 | 0 / 3 | 0 |
| REINFORCE | 0, 1, 2 | 135.3 ± 56.6 | 0 / 3 | 0 |

Search scores for comparison (Tables 5 to 7): PPO 1,786; DQN 1,216; REINFORCE 170.3. With the corrected reward (`--fixed`), PPO seed 0 delivered all three boxes in 30 steps (return 1,709).

To repeat: `python run_pipeline.py recheck <algo> <seed>` for each run, then `python run_pipeline.py seeds`.

---

## Supplementary Figures (not in the report)

Extra plots from `results/plots/`, kept for transparency. They are not part of the report's argument.

**Figure S1.** Evaluation return of the ten configurations of each algorithm (x-axis: configuration index 0–9).

![Figure S1](results/plots/all_methods_reward_curves.png)

**Figure S2.** Best evaluation return per algorithm.

![Figure S2](results/plots/best_avg_reward_comparison.png)

**Figure S3.** Evaluation return against learning rate.

| DQN | PPO | REINFORCE |
|---|---|---|
| ![DQN](results/plots/dqn_avg_reward_vs_learning_rate.png) | ![PPO](results/plots/ppo_avg_reward_vs_learning_rate.png) | ![REINFORCE](results/plots/reinforce_avg_reward_vs_learning_rate.png) |

Not shown: `dqn_convergence_plot.png` and `ppo_convergence_plot.png`. The training scripts record those episodes before `model.learn()`, so they show the untrained policy, not learning progress.

---

## API and Dashboard

Start the API from the repository root:

```bash
uvicorn api.api:app --reload
```

Open the interactive API documentation at:

- http://127.0.0.1:8000/docs

Available endpoints include:

- `GET /experiments/{algo}` - experiment CSV as JSON
- `GET /results/{algo}` - episode CSV as JSON
- `GET /plots/{filename}` - plot image

With the API running, launch Streamlit:

```bash
streamlit run web/webapp.py
```

The dashboard lets the user select DQN, PPO, or REINFORCE and view experiment tables and available plots.

---

## Reproducibility and Limitations

- Set seeds and keep seeds constant across algorithms for a fairer comparison.
- Repeated runs are needed because the environment and RL policies are stochastic.
- The current training scripts contain finite hyperparameter grids and random parameter selection.
- `training/pg_training.py` saves every PPO run to `models/pg/ppo_run<N>.zip` and copies the best one to `models/pg/ppo_final.zip`, which `main.py` loads.
- `main.py` is an interactive Pygame demonstration and requires a desktop display.
- Relative file paths require commands to be run from the repository root.
- TensorBoard log directories and CSV outputs may be regenerated by rerunning experiments.
- No license file is currently included.

---

## Troubleshooting

- Run every command from the repository root, so relative paths resolve.
- `ModuleNotFoundError`: install the requirements into the Python you run with (`python -m pip install -r requirements.txt`). On Windows with several Python versions, use the same one for both, for example `py -3.12 -m pip install -r requirements.txt` and `py -3.12 run_pipeline.py`.
- `main.py` needs a trained model at `models/pg/ppo_final.zip`. Models are not committed, so run `python training/pg_training.py` first; it saves the best PPO run there.
- `scripts/06_record_random_agent_gif.py` needs `imageio`, and the dashboard needs `streamlit`.

---

## Report

This repository is the supplementary code of the course report *Applying Artificial Intelligence to Vaccine Cold-Chain Delivery: A Reinforcement Learning Comparison of DQN, REINFORCE and PPO* (Appendix A). Table and figure numbers in this README follow the report.

---

## Acknowledgement

Built with Gymnasium, Stable-Baselines3, PyTorch, Pygame, FastAPI, Streamlit, Pandas, and Matplotlib.
