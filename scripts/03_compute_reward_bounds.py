#!/usr/bin/env python3
"""
Step 03 (bounds): reference levels for the evaluation return (report Sections 3.4 and 5.5).

Computed directly from environment/custom_env.py, with no training:
  1. Random agent      1,000 episodes of uniformly random actions (numpy seed 0).
  2. Fastest delivery  shortest action sequence that delivers all three boxes,
                       by breadth-first search over (time, position, boxes, load, deliveries).
  3. Reward bounds     backward dynamic programming over all 200 steps: the highest return
                       possible with completion, and the highest possible WITHOUT completion.
  4. Discounted value  of the fastest and of the return-maximising (delaying) policy, gamma 0.98 / 0.99.

The layout and the obstacle motion are deterministic, so 2 to 4 are exact.
A copy of the environment's step() is used for speed; it is checked against the real
environment on 200 random episodes before anything is computed.

Outputs (results/reward_bounds/):
  warehouse.reward_bounds.summary.csv          one row per reference level (the numbers in the report)
  warehouse.random_agent.returns.csv           return of each random episode
  warehouse.fastest_vs_delaying.per_step.csv   per-step reward of both policies (Figure 6)
Run time: about one minute.
"""
import csv
import os
import sys
from collections import deque

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)
from environment.custom_env import WarehouseEnv  # noqa: E402

OUT = os.path.join(ROOT, "results", "reward_bounds")
G, T = 8, 200
ITEMS = [(2, 2), (5, 1), (6, 5)]
TARGETS = [(7, 0), (0, 0)]
MOVES = {0: (0, -1), 1: (0, 1), 2: (1, 0), 3: (-1, 0)}

# Obstacles move before the robot acts; their path does not depend on the robot, so record it once.
_env = WarehouseEnv()
_env.reset()
OBSTACLES = [None]
for _t in range(1, T + 1):
    _env._move_obstacles()
    OBSTACLES.append({tuple(o) for o in _env.obstacles})


def dist(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def step(t, pos, items, carry, delivered, action):
    """Same rules as WarehouseEnv.step(). State = (steps taken, robot cell, boxes left, load, deliveries)."""
    t += 1
    r = -0.05
    if action < 4:
        dx, dy = MOVES[action]
        new = (max(0, min(G - 1, pos[0] + dx)), max(0, min(G - 1, pos[1] + dy)))
        if new in OBSTACLES[t]:
            r -= 10
        else:
            old, pos = pos, new
            goals = [ITEMS[i] for i in items] if carry == 0 else (TARGETS if carry > 0 else [])
            if goals:
                nearest = min(goals, key=lambda g: dist(g, pos))
                if dist(nearest, pos) < dist(nearest, old):
                    r += 1
    elif action == 4:
        hit = [i for i in items if ITEMS[i] == pos]
        if carry >= 5 or not hit:
            r -= 2
        else:
            items = tuple(i for i in items if i != hit[0])
            carry += 1
            r += 80 if not items else 50
    else:
        if carry == 0:
            r -= 2
        elif pos in TARGETS:
            carry -= 1
            delivered += 1
            r += 300 if (not items and carry == 0) else (120 if delivered == 2 else 100)
        else:
            r -= 5
    done = completed = False
    if not items and carry == 0:
        r += 1000
        done = completed = True
    elif len(items) == 1:
        r += 5  # "final item bonus", paid on every step while one box is left
    if t >= T:
        done = True
        if items or carry:
            r -= 20
    return r, (t, pos, items, carry, delivered), done, completed


START = (0, (1, G - 2), (0, 1, 2), 0, 0)


def check_against_environment(episodes=200, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(episodes):
        env = WarehouseEnv()
        env.reset()
        s = START
        for _ in range(T):
            a = int(rng.integers(6))
            _, r_env, d_env, _, _ = env.step(a)
            r, s, d, _ = step(*s, a)
            assert abs(r - r_env) < 1e-9 and d == d_env, "copy of step() differs from the environment"
            if d:
                break
    print(f"Checked: copy of step() matches the environment on {episodes} random episodes.")


def random_agent(episodes=1000, seed=0):
    rng = np.random.default_rng(seed)
    returns, completed = [], 0
    for _ in range(episodes):
        env = WarehouseEnv()
        env.reset()
        total = 0.0
        while True:
            _, r, done, _, _ = env.step(int(rng.integers(6)))
            total += r
            if done:
                break
        completed += (not env.items and env.carrying == 0)
        returns.append(total)
    return np.array(returns), completed


def fastest_delivery():
    queue, seen = deque([(START, [])]), {START}
    while queue:
        s, path = queue.popleft()
        for a in range(6):
            _, s2, done, completed = step(*s, a)
            if completed:
                return path + [a]
            if not done and s2 not in seen:
                seen.add(s2)
                queue.append((s2, path + [a]))


def best_return(allow_completion):
    """Backward DP (memoised): highest undiscounted return from START, and the policy that gets it."""
    sys.setrecursionlimit(10000)
    memo = {}

    def value(s):
        if s not in memo:
            best, best_a = -1e18, None
            for a in range(6):
                r, s2, done, completed = step(*s, a)
                if completed and not allow_completion:
                    continue
                v = r + (0.0 if done else value(s2)[0])
                if v > best:
                    best, best_a = v, a
            memo[s] = (best, best_a)
        return memo[s]

    v = value(START)[0]
    s, path = START, []
    while True:
        a = memo[s][1]
        _, s, done, _ = step(*s, a)
        path.append(a)
        if done:
            break
    return v, path


def rewards_of(path):
    s, out, completed = START, [], False
    for a in path:
        r, s, done, completed = step(*s, a)
        out.append(r)
        if done:
            break
    return out, completed


def discounted(rewards, gamma):
    return sum(r * gamma ** k for k, r in enumerate(rewards))


def main():
    os.makedirs(OUT, exist_ok=True)
    check_against_environment()

    rand, rand_done = random_agent()
    fast_path = fastest_delivery()
    fast_r, _ = rewards_of(fast_path)
    best_v, best_path = best_return(True)
    best_r, best_done = rewards_of(best_path)
    nocomp_v, _ = best_return(False)

    rows = [
        ("random_agent_mean_return", round(rand.mean(), 2), "1,000 random episodes, numpy seed 0"),
        ("random_agent_sd_return", round(rand.std(), 2), "standard deviation of the same episodes"),
        ("random_agent_completions", rand_done, "out of 1,000"),
        ("fastest_completion_steps", len(fast_path), "breadth-first search"),
        ("fastest_completion_return", round(sum(fast_r), 2), "undiscounted"),
        ("max_return_without_completion", round(nocomp_v, 2), "DP; any score below this can come from an agent that never finishes"),
        ("max_return_overall", round(best_v, 2), f"DP; policy completes at step {len(best_path)}: {best_done}"),
    ]
    for g in (0.98, 0.99):
        rows.append((f"fastest_discounted_return_gamma_{g}", round(discounted(fast_r, g), 1), "value an agent with this gamma sees"))
        rows.append((f"delaying_discounted_return_gamma_{g}", round(discounted(best_r, g), 1), "same, for the return-maximising policy"))

    with open(os.path.join(OUT, "warehouse.reward_bounds.summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value", "note"])
        w.writerows(rows)
    with open(os.path.join(OUT, "warehouse.random_agent.returns.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "return"])
        w.writerows((i + 1, round(x, 2)) for i, x in enumerate(rand))
    with open(os.path.join(OUT, "warehouse.fastest_vs_delaying.per_step.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "fastest_reward", "delaying_reward"])
        for k in range(max(len(fast_r), len(best_r))):
            w.writerow([k + 1, fast_r[k] if k < len(fast_r) else "", best_r[k] if k < len(best_r) else ""])

    print("\nReference levels (report Sections 3.4 and 5.5):")
    for name, value, _ in rows:
        print(f"  {name:<40} {value}")
    print(f"\nSaved in {OUT}")


if __name__ == "__main__":
    main()
