#!/usr/bin/env python3
"""
Step 07 (seeds): summarise the seed reruns made with step 05 (recheck).

Reads every results/reward_check/<algo>_seed<N>_<orig|fixed>[_long]/eval.json and writes
  results/reward_check/seed_summary.per_run.csv   one row per run
  results/reward_check/seed_summary.csv           one row per algorithm and reward:
                                                  seeds, mean and SD of the return, missions completed,
                                                  mean boxes delivered
"""
import csv
import glob
import json
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "reward_check")


def main():
    runs = []
    for path in sorted(glob.glob(os.path.join(OUT, "*", "eval.json"))):
        with open(path) as f:
            e = json.load(f)
        reward = ("corrected" if e.get("fixed") else "original") + (" (3x budget)" if e.get("long") else "")
        runs.append(dict(algorithm=e["algo"].upper(), reward=reward, seed=e["seed"], return_=round(e["ret"], 1),
                         delivered=e["deliveries"], steps=e["steps"], completed=e["completed"]))
    if not runs:
        raise SystemExit("No eval.json files found. Run step 05 first, e.g.: python run_pipeline.py recheck ppo 1")

    with open(os.path.join(OUT, "seed_summary.per_run.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0]))
        w.writeheader()
        w.writerows(sorted(runs, key=lambda r: (r["reward"], r["algorithm"], r["seed"])))

    groups = {}
    for r in runs:
        groups.setdefault((r["algorithm"], r["reward"]), []).append(r)
    rows = []
    for (algo, reward), g in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        ret = [r["return_"] for r in g]
        rows.append(dict(algorithm=algo, reward=reward, seeds=" ".join(str(r["seed"]) for r in sorted(g, key=lambda r: r["seed"])),
                         n=len(g), mean_return=round(st.mean(ret), 1), sd_return=round(st.stdev(ret), 1) if len(ret) > 1 else "",
                         completed=f"{sum(r['completed'] for r in g)} / {len(g)}",
                         mean_delivered=round(st.mean(r["delivered"] for r in g), 2)))
    with open(os.path.join(OUT, "seed_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'Algorithm':<10} {'Reward':<24} {'Seeds':<10} {'Return mean ± SD':<20} {'Completed':<10} Delivered")
    for r in rows:
        sd = f" ± {r['sd_return']}" if r["sd_return"] != "" else ""
        print(f"{r['algorithm']:<10} {r['reward']:<24} {r['seeds']:<10} {str(r['mean_return']) + sd:<20} {r['completed']:<10} {r['mean_delivered']}")
    print("\nSaved: results/reward_check/seed_summary.csv and seed_summary.per_run.csv")


if __name__ == "__main__":
    main()
