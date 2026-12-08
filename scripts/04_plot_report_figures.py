#!/usr/bin/env python3
"""
Step 04 (figures): draw the report's data figures from the committed CSV files.

Inputs:  results/dqn_experiments.csv, ppo_experiments.csv, reinforce_experiments.csv  (Tables 4 to 7)
         results/reward_bounds/*.csv                                                  (step 03)
Outputs (results/plots/):
  fig03_warehouse_layout.png             Figure 3  start layout, read from environment/custom_env.py
  fig04_return_vs_reference_levels.png   Figure 4  all thirty runs, medians and reference levels
  fig05_ppo_return_by_rollout_length.png Figure 5  PPO return by n_steps
  fig06_fastest_vs_delaying_return.png   Figure 6  cumulative return, fastest vs reward-maximising policy
"""
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
from environment.custom_env import WarehouseEnv  # noqa: E402

RES = os.path.join(ROOT, "results")
BOUNDS = os.path.join(RES, "reward_bounds")
PLOTS = os.path.join(RES, "plots")
BLUE, ORANGE, GREEN, GREY = "#2a7ae2", "#f47530", "#00b894", "#666666"
plt.rcParams.update({"font.family": "serif", "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5",
                     "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight"})


def thousands(x):
    return f"{x:,.0f}".replace("-", "−")


def need(path):
    if not os.path.exists(path):
        sys.exit(f"Missing {path}. Run step 03 first: python run_pipeline.py bounds")
    return path


def bounds():
    s = pd.read_csv(need(os.path.join(BOUNDS, "warehouse.reward_bounds.summary.csv")))
    return dict(zip(s["quantity"], s["value"].astype(float)))


def jitter(n, width=0.18):
    return np.linspace(-width, width, n) if n > 1 else np.zeros(1)


def fig03_layout():
    env = WarehouseEnv()
    env.reset()
    fig, ax = plt.subplots(figsize=(5.2, 5.8))
    g = env.grid_size
    ax.set_xlim(-0.5, g - 0.5); ax.set_ylim(g - 0.5, -0.5)
    ax.set_xticks(range(g)); ax.set_yticks(range(g)); ax.grid(False)
    for k in range(g + 1):
        ax.axhline(k - 0.5, color="#cccccc", lw=1); ax.axvline(k - 0.5, color="#cccccc", lw=1)
    names = {(7, 0): "HF-A", (0, 0): "HF-B"}
    for t in env.targets:
        ax.add_patch(plt.Rectangle((t[0] - 0.42, t[1] - 0.42), 0.84, 0.84, color=GREEN))
        ax.text(t[0], t[1], names.get(tuple(t), "HF"), ha="center", va="center", color="white", weight="bold", fontsize=10)
    for i, it in enumerate(env.items):
        ax.add_patch(plt.Rectangle((it[0] - 0.28, it[1] - 0.28), 0.56, 0.56, color=ORANGE))
        ax.text(it[0], it[1], f"V{i + 1}", ha="center", va="center", color="white", weight="bold", fontsize=10)
    for o, d in zip(env.obstacles, env.obstacle_directions):
        ax.add_patch(plt.Rectangle((o[0] - 0.36, o[1] - 0.36), 0.72, 0.72, facecolor="#8c8c8c", hatch="//", edgecolor="white"))
        ax.annotate("", xy=(o[0] + 0.75 * d[0], o[1] + 0.75 * d[1]), xytext=(o[0] + 0.45 * d[0], o[1] + 0.45 * d[1]),
                    arrowprops=dict(arrowstyle="->", lw=2))
    r = env.robot_pos
    ax.add_patch(plt.Circle((r[0], r[1]), 0.32, color=BLUE))
    ax.text(r[0], r[1], "R", ha="center", va="center", color="white", weight="bold")
    ax.set_xlabel("x (column)"); ax.set_ylabel("y (row)")
    return save(fig, "fig03_warehouse_layout.png")


def fig04_overview():
    b = bounds()
    data = {name: pd.read_csv(need(os.path.join(RES, f"{name.lower()}_experiments.csv")))["avg_reward"].values
            for name in ("DQN", "REINFORCE", "PPO")}
    colours = {"DQN": BLUE, "REINFORCE": ORANGE, "PPO": GREEN}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    top = max(2000, b["fastest_completion_return"] + 300)
    no_comp = b["max_return_without_completion"]
    ax.axhspan(no_comp, top, color=GREEN, alpha=0.1, lw=0)
    ax.axhline(no_comp, color=GREEN, lw=1.5)
    ax.axhline(b["fastest_completion_return"], color=GREY, ls="--", lw=1.2)
    ax.axhline(b["random_agent_mean_return"], color=GREY, ls=":", lw=1.2)
    ax.text(-0.45, no_comp - 40, f"max. return without completing ({thousands(no_comp)})", va="top", color=GREY, fontsize=10)
    ax.text(-0.45, b["fastest_completion_return"] - 40, f"fastest completion ({thousands(b['fastest_completion_return'])})", va="top", color=GREY, fontsize=10)
    ax.text(-0.45, b["random_agent_mean_return"] - 20, f"random agent mean ({thousands(b['random_agent_mean_return'])})", va="top", color=GREY, fontsize=10)
    ax.text(1, top - 40, "zone reachable only by completing the mission", ha="center", va="top", fontsize=10)
    for i, (name, vals) in enumerate(data.items()):
        order = np.argsort(vals)
        ax.scatter(i + jitter(len(vals))[np.argsort(order)], vals, s=60, color=colours[name], edgecolor="white", zorder=3)
        ax.hlines(np.median(vals), i - 0.3, i + 0.3, color="#1a1a1a", lw=2.5, zorder=4)
    ax.set_xticks(range(3)); ax.set_xticklabels(data.keys()); ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(min(-700, min(min(v) for v in data.values()) - 100), top)
    ax.set_ylabel("Evaluation return per run")
    return save(fig, "fig04_return_vs_reference_levels.png")


def fig05_ppo_rollout():
    no_comp = bounds()["max_return_without_completion"]
    ppo = pd.read_csv(need(os.path.join(RES, "ppo_experiments.csv")))
    groups = sorted(ppo["n_steps"].unique())
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhspan(no_comp, 2050, color=GREEN, alpha=0.1, lw=0)
    ax.axhline(no_comp, color=GREEN, lw=1.5)
    ax.text(-0.42, no_comp - 40, thousands(no_comp), va="top", color=GREY, fontsize=10)
    for i, n in enumerate(groups):
        v = ppo.loc[ppo["n_steps"] == n, "avg_reward"].values
        ax.scatter(i + jitter(len(v), 0.12), v, s=60, color=GREEN, edgecolor="white", zorder=3)
        ax.text(i, 2250, f"median {thousands(np.median(v))}\n{(v > no_comp).sum()} of {len(v)} certain completions",
                ha="center", va="top", fontsize=11)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([f"n_steps = {n:,}" for n in groups])
    ax.grid(axis="x", visible=False); ax.set_xlim(-0.5, len(groups) - 0.5); ax.set_ylim(-700, 2300)
    ax.set_ylabel("PPO evaluation return")
    return save(fig, "fig05_ppo_return_by_rollout_length.png")


def fig06_fastest_vs_delaying():
    d = pd.read_csv(need(os.path.join(BOUNDS, "warehouse.fastest_vs_delaying.per_step.csv")))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for col, colour, label in (("fastest_reward", BLUE, "fastest delivery"), ("delaying_reward", ORANGE, "reward-maximising policy")):
        r = d[col].dropna().values
        c = np.concatenate([[0], np.cumsum(r)])
        ax.plot(range(len(c)), c, color=colour, lw=2.5, label=label)
        ax.scatter([len(c) - 1], [c[-1]], color=colour, zorder=3)
    nf = d["fastest_reward"].dropna().size
    fast_total = d["fastest_reward"].sum(); delay_total = d["delaying_reward"].sum()
    ax.text(nf + 4, fast_total, f"fastest delivery:\nmission done at step {nf},\nreturn {thousands(fast_total)}", va="top", fontsize=11)
    ax.text(197, delay_total + 150, f"reward-maximising policy:\nleaves last box on floor,\ncollects +5 per step,\n"
            f"completes at step {d['delaying_reward'].dropna().size},\nreturn {thousands(delay_total)}", ha="right", va="top", fontsize=11)
    ax.set_xlim(0, 205); ax.set_xlabel("Time step"); ax.set_ylabel("Cumulative (undiscounted) return")
    return save(fig, "fig06_fastest_vs_delaying_return.png")


def save(fig, name):
    os.makedirs(PLOTS, exist_ok=True)
    path = os.path.join(PLOTS, name)
    fig.savefig(path); plt.close(fig)
    print("Saved:", os.path.relpath(path, ROOT))
    return path


if __name__ == "__main__":
    matplotlib.use("Agg")
    for make in (fig03_layout, fig04_overview, fig05_ppo_rollout, fig06_fastest_vs_delaying):
        make()
