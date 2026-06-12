"""
Train a single GENERALIST PPO agent across the whole fleet of simulated sites.

Uses domain randomization: each episode the env samples a different site from the
TRAINING fleet, so the agent must learn a policy that works across many firewall
policies rather than memorizing one. We periodically measure performance on both the
training sites and the HELD-OUT sites (never seen in training) to track generalization.

Usage:
    python train_fleet.py --timesteps 400000
"""

from __future__ import annotations

import argparse
import csv
import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from waf_rl.env import WafEvasionEnv
from waf_rl.targets import TRAIN_TARGETS, TEST_TARGETS
from waf_rl.evaluation import evaluate
from waf_rl.mutations import EXTENDED_MUTATIONS


def build_pool(targets):
    return [t.build() for t in targets]


def make_env(pool, max_steps, mutations=None):
    def _f():
        return WafEvasionEnv(waf_pool=pool, max_steps=max_steps, mutations=mutations)
    return _f


class FleetCurveCallback(BaseCallback):
    """Periodically log mean bypass rate on training sites and unseen sites."""

    def __init__(self, train_targets, test_targets, max_steps, every, csv_path, verbose=1,
                 mutations=None):
        super().__init__(verbose)
        self.train_targets, self.test_targets = train_targets, test_targets
        self.max_steps, self.every, self.csv_path = max_steps, every, csv_path
        self.mutations = mutations
        self.rows, self._last = [], 0

    def _mean_rate(self, targets):
        rates = [evaluate(self.model, t.build(), max_steps=self.max_steps,
                          attempts_per_seed=3, collect_examples=False,
                          mutations=self.mutations)["overall_success_rate"]
                 for t in targets]
        return sum(rates) / len(rates)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.every:
            self._last = self.num_timesteps
            tr, te = self._mean_rate(self.train_targets), self._mean_rate(self.test_targets)
            self.rows.append((self.num_timesteps, tr, te))
            if self.verbose:
                print(f"  [t={self.num_timesteps:>7}] train sites={tr:.1%}  unseen sites={te:.1%}")
        return True

    def _on_training_end(self) -> None:
        with open(self.csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestep", "train_rate", "test_rate"])
            w.writerows(self.rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=400_000)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--extended", action="store_true",
                    help="use the EXTENDED 23-action space (else the canonical 19)")
    args = ap.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("runs", exist_ok=True)

    mutations = EXTENDED_MUTATIONS if args.extended else None
    tag = "_ext" if args.extended else ""
    pool = build_pool(TRAIN_TARGETS)
    venv = DummyVecEnv([make_env(pool, args.max_steps, mutations) for _ in range(args.n_envs)])
    model = PPO(
        "MlpPolicy", venv, verbose=0,
        n_steps=512, batch_size=128, n_epochs=10,
        gamma=0.99, gae_lambda=0.95, ent_coef=0.01, learning_rate=3e-4,
        tensorboard_log="runs/tb",
    )
    cb = FleetCurveCallback(
        TRAIN_TARGETS, TEST_TARGETS, args.max_steps,
        every=max(20_000, args.timesteps // 20), csv_path=f"runs/curve_fleet{tag}.csv",
        mutations=mutations,
    )
    space = "EXTENDED (23-action)" if args.extended else "canonical (19-action)"
    print(f"Training GENERALIST [{space}] across {len(TRAIN_TARGETS)} sites "
          f"({len(TEST_TARGETS)} held out) for {args.timesteps:,} steps ...")
    model.learn(total_timesteps=args.timesteps, callback=cb)
    model.save(f"models/ppo_generalist{tag}.zip")
    print(f"saved models/ppo_generalist{tag}.zip")


if __name__ == "__main__":
    main()
