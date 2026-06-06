"""
Train a PPO agent directly against the LIVE stack (VulnShop behind real ModSecurity+CRS).

The reward is paid only for TRUE exploitation (evade CRS AND exploit the app), so the agent
must discover bypasses that are both WAF-evading and functional — e.g. comment-style auth
bypass that survives CRS. This is the most rigorous result in the project.

Prereq:  scripts/run_apps.sh <paranoia>   (the live stack must be up)
Usage:   python train_real.py --timesteps 40000
"""

from __future__ import annotations

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from waf_rl.real_env import RealAppEnv


def make_env(max_steps):
    def _f():
        return RealAppEnv(max_steps=max_steps)
    return _f


class ExploitCallback(BaseCallback):
    """Count true exploits found during training (rolling)."""

    def __init__(self, verbose=1):
        super().__init__(verbose)
        self.exploits = 0
        self._last = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if info.get("exploited"):
                self.exploits += 1
        if self.num_timesteps - self._last >= 5000:
            self._last = self.num_timesteps
            if self.verbose:
                print(f"  [t={self.num_timesteps:>6}] true exploits discovered so far: {self.exploits}")
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=40_000)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--n-envs", type=int, default=6)
    args = ap.parse_args()
    os.makedirs("models", exist_ok=True)

    try:
        venv = SubprocVecEnv([make_env(args.max_steps) for _ in range(args.n_envs)])
    except Exception:
        venv = DummyVecEnv([make_env(args.max_steps) for _ in range(args.n_envs)])

    model = PPO(
        "MlpPolicy", venv, verbose=0,
        n_steps=256, batch_size=128, n_epochs=8,
        gamma=0.99, ent_coef=0.03, learning_rate=3e-4,
    )
    print(f"Training against the LIVE stack for {args.timesteps:,} steps ...")
    model.learn(total_timesteps=args.timesteps, callback=ExploitCallback())
    model.save("models/ppo_real.zip")
    print("saved models/ppo_real.zip")
    venv.close()


if __name__ == "__main__":
    main()
