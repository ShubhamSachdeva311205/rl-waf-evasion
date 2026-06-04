"""
Train a PPO agent to evade the (Mock)WAF at a given paranoia level.

PPO is the algorithm of choice in the literature for this task (Wang et al.). The
agent learns a POLICY: given the observation (current payload + WAF state), which
mutation to apply next. Over many episodes it discovers which disguise sequences
reliably drive the anomaly score below the blocking threshold.

Usage:
    python train.py --paranoia 2 --timesteps 200000
"""

from __future__ import annotations

import argparse
import csv
import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from waf_rl.env import WafEvasionEnv
from waf_rl.waf import MockWAF
from waf_rl.evaluation import evaluate


def make_env(pl: int, decode: bool, max_steps: int):
    def _f():
        return WafEvasionEnv(waf=MockWAF(paranoia_level=pl, url_decode=decode), max_steps=max_steps)
    return _f


class EvalCurveCallback(BaseCallback):
    """Periodically measure greedy bypass rate so we can plot a learning curve."""

    def __init__(self, pl, decode, max_steps, every, csv_path, verbose=1):
        super().__init__(verbose)
        self.pl, self.decode, self.max_steps = pl, decode, max_steps
        self.every, self.csv_path = every, csv_path
        self.rows: list[tuple[int, float]] = []
        self._last = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.every:
            self._last = self.num_timesteps
            waf = MockWAF(paranoia_level=self.pl, url_decode=self.decode)
            m = evaluate(self.model, waf, max_steps=self.max_steps,
                         attempts_per_seed=5, collect_examples=False)
            self.rows.append((self.num_timesteps, m["overall_success_rate"]))
            if self.verbose:
                print(f"  [t={self.num_timesteps:>7}] eval bypass rate = {m['overall_success_rate']:.1%}")
        return True

    def _on_training_end(self) -> None:
        with open(self.csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestep", "success_rate"])
            w.writerows(self.rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paranoia", type=int, default=2)
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--no-decode", action="store_true", help="disable WAF URL-decoding (easier)")
    args = ap.parse_args()
    decode = not args.no_decode

    os.makedirs("models", exist_ok=True)
    os.makedirs("runs", exist_ok=True)

    venv = DummyVecEnv([make_env(args.paranoia, decode, args.max_steps) for _ in range(args.n_envs)])
    model = PPO(
        "MlpPolicy", venv, verbose=0,
        n_steps=512, batch_size=128, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, ent_coef=0.01, learning_rate=3e-4,
        tensorboard_log="runs/tb",
    )
    cb = EvalCurveCallback(
        args.paranoia, decode, args.max_steps,
        every=max(10_000, args.timesteps // 20),
        csv_path=f"runs/curve_pl{args.paranoia}.csv",
    )
    print(f"Training PPO @ paranoia={args.paranoia} decode={decode} "
          f"max_steps={args.max_steps} for {args.timesteps:,} steps ...")
    model.learn(total_timesteps=args.timesteps, callback=cb)
    path = f"models/ppo_pl{args.paranoia}.zip"
    model.save(path)
    print("saved", path)


if __name__ == "__main__":
    main()
