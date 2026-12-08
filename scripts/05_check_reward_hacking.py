#!/usr/bin/env python3
"""
Supplementary script for Sections 4.3-4.4 and 5.3-5.4 of the report.
Run from the repository root (or through run_pipeline.py recheck ...):

    python scripts/05_check_reward_hacking.py ppo 0             # original reward, seed 0
    python scripts/05_check_reward_hacking.py dqn 1 --fixed     # corrected reward, seed 1
    python scripts/05_check_reward_hacking.py ppo 2 --fixed --long   # corrected reward, 3x budget

Watch the robot (opens the pygame window after training):
    python scripts/05_check_reward_hacking.py ppo 0 --fixed --render
Replay a model you already trained, without training again:
    python scripts/05_check_reward_hacking.py ppo 0 --fixed --replay
Slower or faster playback: add --fps 2 (default 4 steps per second).

It retrains the best configuration of one algorithm with a given seed, then replays
the greedy policy for one episode and counts what the robot actually did.
"""
import os, sys, json, time, argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from environment.custom_env import WarehouseEnv


class FixedRewardEnv(WarehouseEnv):
    """Same task, two reward loopholes closed:
    1) potential-based shaping (Ng et al. 1999) replaces '+1 if closer to the nearest objective';
    2) the +5 'final item' bonus is paid once, not on every step."""
    GAMMA = 1.0

    def _phi(self):
        x, y = self.robot_pos
        goals = self.targets if self.carrying > 0 else (self.items or self.targets)
        return -min(abs(g[0] - x) + abs(g[1] - y) for g in goals)

    def reset(self, seed=None, options=None):
        out = super().reset(seed=seed, options=options)
        self._bonus_paid = False
        return out

    def _move(self, action):
        r = super()._move(action)
        return -10 if r == -10 else 0          # keep collision penalty, drop old shaping

    def step(self, action):
        phi0, n_items, paid = self._phi(), len(self.items), self._bonus_paid
        obs, r, term, trunc, info = super().step(action)
        if len(self.items) == 1:               # original env added +5 here on every step
            r -= 5.0
            if not paid and n_items == 2:      # pay it once, when the 2nd box is picked up
                r += 5.0
                self._bonus_paid = True
        r += self.GAMMA * self._phi() - phi0
        return obs, r, term, trunc, info


ACTIONS = ["North", "South", "East", "West", "Pick", "Drop"]


def replay(env_cls, act, render=False, fps=4):
    env = env_cls(render_mode="human" if render else None); obs, _ = env.reset()
    ev = dict(picks=0, deliveries=0, collisions=0, steps=0, completed=False, ret=0.0)
    if render:
        import pygame
        env.render(); time.sleep(1.5)               # show the start position
    for _ in range(200):
        n_items, n_del = len(env.items), env.delivered_items
        a = act(obs)
        obs, r, term, trunc, _ = env.step(a)
        ev["ret"] += r; ev["steps"] += 1
        ev["picks"] += len(env.items) < n_items
        ev["deliveries"] += env.delivered_items > n_del
        ev["collisions"] += -11 < r <= -9.9
        if render:
            for e in pygame.event.get():            # keep the window responsive; close it to stop
                if e.type == pygame.QUIT:
                    render = False; pygame.quit(); break
            if render:
                env.render(); time.sleep(max(0.0, 1.0 / fps - 0.125))
            print(f"step {ev['steps']:3d}  {ACTIONS[a]:5s}  reward {r:+8.2f}  total {ev['ret']:8.2f}  "
                  f"carrying {env.carrying}  boxes left {len(env.items)}  delivered {env.delivered_items}")
        if term:
            ev["completed"] = not env.items and env.carrying == 0
            break
    if render:
        time.sleep(2); 
        try:
            import pygame; pygame.quit()
        except Exception:
            pass
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("algo", choices=["ppo", "dqn", "reinforce"]); ap.add_argument("seed", type=int)
    ap.add_argument("--fixed", action="store_true"); ap.add_argument("--long", action="store_true")
    ap.add_argument("--render", action="store_true", help="watch the trained robot in a pygame window")
    ap.add_argument("--replay", action="store_true", help="load the saved model instead of training (implies --render)")
    ap.add_argument("--fps", type=float, default=4, help="playback speed in steps per second")
    a = ap.parse_args()
    if a.replay: a.render = True
    Env = FixedRewardEnv if a.fixed else WarehouseEnv
    np.random.seed(a.seed); torch.manual_seed(a.seed)
    tag = f"{a.algo}_seed{a.seed}_{'fixed' if a.fixed else 'orig'}{'_long' if a.long else ''}"
    out = f"./results/reward_check/{tag}"; os.makedirs(out, exist_ok=True)
    mult = 3 if a.long else 1
    os.makedirs("./models/reward_check", exist_ok=True)
    model_path = f"./models/reward_check/{tag}"
    if a.replay and not os.path.exists(model_path + (".pt" if a.algo == "reinforce" else ".zip")):
        sys.exit(f"No saved model at {model_path}. Run the same command once without --replay to train it.")
    if a.algo in ("ppo", "dqn"):
        from stable_baselines3 import PPO, DQN
        from stable_baselines3.common.env_util import make_vec_env
        env = make_vec_env(lambda: Env(), n_envs=4, seed=a.seed, monitor_dir=out)
        if a.replay:
            m = (PPO if a.algo == "ppo" else DQN).load(model_path)
        elif a.algo == "ppo":   # best config, row 5 of ppo_experiments.csv
            m = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=5, gamma=0.98,
                    gae_lambda=0.9, clip_range=0.3, ent_coef=0.01, policy_kwargs=dict(net_arch=[256, 256]), seed=a.seed, verbose=1)
            print('Training PPO... progress is printed below.'); m.learn(200_000 * mult)
        else:                 # best config, row 5 of dqn_experiments.csv
            m = DQN("MlpPolicy", env, learning_rate=3e-4, buffer_size=200_000, learning_starts=1000, batch_size=128,
                    tau=0.9, gamma=0.98, train_freq=8, gradient_steps=8, target_update_interval=500,
                    exploration_fraction=0.4, exploration_initial_eps=1.0, exploration_final_eps=0.01,
                    policy_kwargs=dict(net_arch=[256, 256]), seed=a.seed, verbose=1)
            print('Training DQN... progress is printed below.'); m.learn(100_000 * mult)
        if not a.replay:
            m.save(model_path); print(f"Model saved to {model_path}.zip")
        ev = replay(Env, lambda o: int(m.predict(o, deterministic=True)[0]), a.render, a.fps)
    else:                     # REINFORCE, best config: lr 0.001, gamma 0.99, 2000 episodes
        import torch.nn as nn
        from torch.distributions import Categorical
        pol = nn.Sequential(nn.Linear(196, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 6), nn.Softmax(-1))
        opt = torch.optim.Adam(pol.parameters(), lr=1e-3); env = Env(); log = []
        if a.replay:
            pol.load_state_dict(torch.load(model_path + ".pt"))
        for ep in range(0 if a.replay else 2000):
            s, _ = env.reset(); lps, rs = [], []
            for _ in range(200):
                d = Categorical(pol(torch.from_numpy(s).float())); act = d.sample(); lps.append(d.log_prob(act))
                s, r, term, trunc, _ = env.step(act.item()); rs.append(r)
                if term or trunc: break
            G, ret = 0.0, []
            for r in reversed(rs): G = r + 0.99 * G; ret.insert(0, G)
            ret = torch.tensor(ret)
            if ret.std() > 0: ret = (ret - ret.mean()) / (ret.std() + 1e-8)
            loss = -(torch.stack(lps) * ret).sum(); opt.zero_grad(); loss.backward(); opt.step(); log.append(sum(rs))
            if (ep + 1) % 100 == 0:
                print(f"REINFORCE episode {ep + 1}/2000  mean return of last 100: {np.mean(log[-100:]):.1f}")
        if not a.replay:
            np.savetxt(f"{out}/train_rewards.csv", np.array(log), delimiter=",")
            torch.save(pol.state_dict(), model_path + ".pt"); print(f"Model saved to {model_path}.pt")
        with torch.no_grad():
            ev = replay(Env, lambda o: int(pol(torch.from_numpy(o).float()).argmax()), a.render, a.fps)
    ev.update(algo=a.algo, seed=a.seed, fixed=a.fixed, long=a.long)
    print("\nRESULT:", "mission COMPLETE" if ev["completed"] else "mission NOT complete",
          f"| boxes picked {ev['picks']} | delivered {ev['deliveries']} | steps {ev['steps']} | return {ev['ret']:.1f}")
    json.dump(ev, open(f"{out}/eval.json", "w"), indent=1); print(ev)


if __name__ == "__main__":
    main()
