#!/usr/bin/env python3
"""
Run this project's analysis. Steps = the numbered scripts in scripts/ (01_..., 02_...),
each with a short name from config.yaml (step_names).

    python run_pipeline.py                   default steps (plots, tensorboard, bounds, figures), then show Figure 4
    python run_pipeline.py bounds            only the step called "bounds"
    python run_pipeline.py bounds figures    only those steps, in order
    python run_pipeline.py from bounds       from "bounds" to the last default step
    python run_pipeline.py step              default steps, pausing after each (Enter = next)
    python run_pipeline.py recheck ppo 0 --fixed     a step with its own options (passed to the script)
    python run_pipeline.py train_dqn         retrain the DQN search (hours) into results/runs/<date_time>/
    python run_pipeline.py train_pg          same for PPO and REINFORCE
    python run_pipeline.py show              only open the figure
    python run_pipeline.py list              list the steps

Step numbers work too (3, from 3). Add "noshow" to skip opening the figure.
Every run is logged in logs/. A failed step stops the run.
"""
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")


def load_config():
    cfg = {}
    path = ROOT / "config.yaml"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split(" #", 1)[0].strip()
            if line and not line.startswith("#") and ":" in line:
                key, value = line.split(":", 1)
                cfg[key.strip()] = value.strip()
    return cfg


def find_steps(cfg):
    """[(1, 'plots', 'scripts/01_plot_search_results.py'), ...] plus the named training steps."""
    words = [w.strip().lower() for w in cfg.get("step_names", "").split(",") if w.strip()]
    steps = []
    for i, f in enumerate(sorted(SCRIPTS.glob("[0-9][0-9]_*.py"))):
        word = words[i] if i < len(words) else f.stem[3:]
        steps.append((int(f.name[:2]), word, f"scripts/{f.name}"))
    for word in ("train_dqn", "train_pg"):
        if cfg.get(word):
            steps.append((0, word, cfg[word]))
    return steps


def show_steps(steps, defaults):
    for n, word, path in steps:
        mark = "default" if word in defaults else "on request"
        print(f"  {n if n else '':>2}  {word:<12} {path:<45} {mark}")


def find(steps, token):
    for step in steps:
        n, word, _ = step
        if token == word or (n and token in (str(n), f"{n:02d}")):
            return step
    return None


def open_figure(cfg):
    target = ROOT / cfg.get("show_figure", "")
    if not target.is_file():
        print("No figure to show yet:", target)
        return
    if cfg.get("show_mode", "tab") == "tab" and os.environ.get("TERM_PROGRAM") == "vscode":
        if subprocess.run("code " + f'"{target}"', shell=True).returncode == 0:
            print("Opened in a VS Code tab:", target.relative_to(ROOT))
            return
    try:
        if sys.platform.startswith("win"):
            os.startfile(target)
        elif sys.platform == "darwin":
            subprocess.run(["open", str(target)])
        else:
            subprocess.run(["xdg-open", str(target)])
        print("Opened:", target.relative_to(ROOT))
    except Exception:
        print("Figure:", target)


def main():
    cfg = load_config()
    steps = find_steps(cfg)
    defaults = [w.strip().lower() for w in cfg.get("default_steps", "").split(",") if w.strip()]
    args = sys.argv[1:]
    low = [a.lower() for a in args]
    if low and low[0] in ("list", "help", "-h", "--help"):
        print(__doc__)
        print("Steps:")
        show_steps(steps, defaults)
        return

    show = "noshow" not in low
    stepwise = "step" in low
    low = [a for a in low if a not in ("noshow", "step", "all")]
    if low == ["show"]:
        open_figure(cfg)
        return

    default_steps = [s for s in steps if s[1] in defaults]
    extra = []
    if not low:
        chosen = default_steps
    elif low[0] == "from" and len(low) > 1 and find(steps, low[1]):
        start = find(steps, low[1])
        chosen = [s for s in default_steps if s[0] >= start[0]]
    else:
        chosen, i = [], 0
        while i < len(args) and args[i].lower() not in ("noshow", "step") and find(steps, args[i].lower()):
            chosen.append(find(steps, args[i].lower()))
            i += 1
        extra = [a for a in args[i:] if a.lower() not in ("noshow", "step")]
        if not chosen:
            sys.exit(f"Unknown step '{args[0]}'. See: python run_pipeline.py list")
        if extra and len(chosen) > 1:
            sys.exit("Options can follow one step only, e.g.: python run_pipeline.py recheck ppo 0 --fixed")

    (ROOT / "logs").mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = ROOT / "logs" / f"run_{stamp}.log"
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8",
               PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))

    with open(log_path, "w", encoding="utf-8") as log:
        def say(text):
            print(text, flush=True)
            log.write(text + "\n")

        say(f"=== {cfg.get('project', ROOT.name)} | {stamp} | steps: {', '.join(w for _, w, _ in chosen)} ===")
        for k, (n, word, path) in enumerate(chosen):
            cwd = ROOT
            if word.startswith("train_"):
                cwd = ROOT / "results" / "runs" / stamp
                cwd.mkdir(parents=True, exist_ok=True)
                say(f"Training output goes to {cwd.relative_to(ROOT)} (the report's CSV files are not touched).")
            say(f"\n--- {word}: {path} {' '.join(extra)} ---")
            proc = subprocess.Popen([sys.executable, str(ROOT / path)] + extra, cwd=cwd, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if proc.wait() != 0:
                say(f"\nFAILED at step '{word}'. Log: {log_path.relative_to(ROOT)}")
                sys.exit(1)
            say(f"--- {word} OK ---")
            if stepwise and k < len(chosen) - 1:
                nxt = chosen[k + 1][1]
                if input(f"\nCheck it, then press Enter for '{nxt}' (q = stop): ").strip().lower() == "q":
                    say(f"Stopped. Continue later with: python run_pipeline.py from {nxt}")
                    break
        say(f"\nDONE. Log: {log_path.relative_to(ROOT)}")

    if show:
        open_figure(cfg)


if __name__ == "__main__":
    main()
