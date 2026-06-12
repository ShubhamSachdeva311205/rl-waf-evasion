"""
Train a DQN agent to evade the (Mock)WAF at a given paranoia level.

This is the DQN side of a DQN-vs-PPO algorithm ablation. The environment, WAF
config (MockWAF with url_decode=True) and max_steps=12 mirror exactly how the
existing PPO agents were trained/evaluated, so the comparison is apples-to-apples.

Unlike PPO (on-policy, many parallel envs), DQN is an off-policy value-based method
that learns from a replay buffer, so we train on a SINGLE env.

Usage:
    python train_dqn.py --paranoia 2 --timesteps 120000
"""

from __future__ import annotations

import argparse
import os

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from waf_rl.env import WafEvasionEnv
from waf_rl.waf import MockWAF
from waf_rl.evaluation import evaluate


class EvalCallback(BaseCallback):
    """Periodically print greedy bypass rate so we can watch DQN learn."""

    def __init__(self, pl, max_steps, every, verbose=1):
        super().__init__(verbose)
        self.pl, self.max_steps, self.every = pl, max_steps, every
        self._last = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.every:
            self._last = self.num_timesteps
            waf = MockWAF(paranoia_level=self.pl, url_decode=True)
            m = evaluate(self.model, waf, max_steps=self.max_steps,
                         attempts_per_seed=5, collect_examples=False)
            if self.verbose:
                print(f"  [t={self.num_timesteps:>7}] eval bypass rate = "
                      f"{m['overall_success_rate']:.1%}")
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paranoia", type=int, default=2)
    ap.add_argument("--timesteps", type=int, default=120_000)
    ap.add_argument("--max-steps", type=int, default=12)
    args = ap.parse_args()

    os.makedirs("models", exist_ok=True)

    # Same WAF + env config as the PPO agents for a fair comparison.
    env = WafEvasionEnv(
        waf=MockWAF(paranoia_level=args.paranoia, url_decode=True),
        max_steps=args.max_steps,
    )

    model = DQN(
        "MlpPolicy", env, verbose=0,
        learning_rate=3e-4,
        buffer_size=100_000,
        learning_starts=2_000,
        batch_size=128,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=1_000,
        exploration_fraction=0.2,
        exploration_final_eps=0.05,
    )

    cb = EvalCallback(
        args.paranoia, args.max_steps,
        every=max(10_000, args.timesteps // 12),
    )
    print(f"Training DQN @ paranoia={args.paranoia} url_decode=True "
          f"max_steps={args.max_steps} for {args.timesteps:,} steps ...")
    model.learn(total_timesteps=args.timesteps, callback=cb)

    path = f"models/dqn_pl{args.paranoia}.zip"
    model.save(path)
    print("saved", path)


if __name__ == "__main__":
    main()
