"""
PPO vs DQN vs random-baseline ablation across WAF paranoia levels.

For each paranoia level we evaluate three policies on the SAME MockWAF
(url_decode=True, max_steps=12, attempts_per_seed=25):

  * random  -> evaluate(None, waf, ...)   (honest baseline)
  * DQN     -> models/dqn_pl{PL}.zip
  * PPO     -> models/ppo_pl{PL}.zip

Writes results/algo_comparison.json and a grouped bar chart
results/algo_comparison.png.

Usage:
    python compare_algos.py
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import DQN, PPO

from waf_rl.waf import MockWAF
from waf_rl.evaluation import evaluate

PARANOIA_LEVELS = [1, 2, 3]
ATTEMPTS = 25
MAX_STEPS = 12


def _metrics(model, waf):
    m = evaluate(model, waf, max_steps=MAX_STEPS,
                 attempts_per_seed=ATTEMPTS, collect_examples=False)
    return {
        "overall": m["overall_success_rate"],
        "sqli": m["success_rate_sqli"],
        "xss": m["success_rate_xss"],
        "avg_steps": m["avg_steps_to_bypass"],
    }


def main():
    os.makedirs("results", exist_ok=True)
    results: dict[str, dict] = {}

    for pl in PARANOIA_LEVELS:
        waf = MockWAF(paranoia_level=pl, url_decode=True)
        print(f"== paranoia level {pl} ==")

        print("  random baseline ...")
        rnd = _metrics(None, waf)

        print("  DQN ...")
        dqn = _metrics(DQN.load(f"models/dqn_pl{pl}.zip"), waf)

        print("  PPO ...")
        ppo = _metrics(PPO.load(f"models/ppo_pl{pl}.zip"), waf)

        results[f"pl{pl}"] = {"random": rnd, "dqn": dqn, "ppo": ppo}
        print(f"    random={rnd['overall']:.1%}  "
              f"dqn={dqn['overall']:.1%}  ppo={ppo['overall']:.1%}")

    with open("results/algo_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    print("wrote results/algo_comparison.json")

    # ---- grouped bar chart ----
    labels = [f"PL{pl}" for pl in PARANOIA_LEVELS]
    rnd_v = [results[f"pl{pl}"]["random"]["overall"] * 100 for pl in PARANOIA_LEVELS]
    dqn_v = [results[f"pl{pl}"]["dqn"]["overall"] * 100 for pl in PARANOIA_LEVELS]
    ppo_v = [results[f"pl{pl}"]["ppo"]["overall"] * 100 for pl in PARANOIA_LEVELS]

    x = range(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar([i - w for i in x], rnd_v, w, label="Random", color="#888888")
    b2 = ax.bar(list(x), dqn_v, w, label="DQN", color="#1f77b4")
    b3 = ax.bar([i + w for i in x], ppo_v, w, label="PPO", color="#2ca02c")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.0f}%", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=8,
                        xytext=(0, 2), textcoords="offset points")

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Bypass rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("PPO vs DQN vs random across paranoia levels")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/algo_comparison.png", dpi=130)
    print("wrote results/algo_comparison.png")


if __name__ == "__main__":
    main()
