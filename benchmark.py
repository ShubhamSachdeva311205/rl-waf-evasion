"""
Benchmark the generalist agent across the whole fleet of simulated sites and make plots.

Outputs:
    results/fleet_metrics.json   - per-site numbers
    results/fleet_heatmap.png    - sites x {Random, PPO overall/SQLi/XSS} evasion-rate heatmap
    results/fleet_bars.png       - per-site PPO vs random bypass rate

Usage:  python benchmark.py
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stable_baselines3 import PPO

from waf_rl.evaluation import evaluate
from waf_rl.targets import TRAIN_TARGETS, TEST_TARGETS, ALL_TARGETS

ATTEMPTS = 25
MAX_STEPS = 12


def main():
    os.makedirs("results", exist_ok=True)
    model = PPO.load("models/ppo_generalist.zip")

    rows = []
    for t in ALL_TARGETS:
        waf = t.build()
        agent = evaluate(model, waf, max_steps=MAX_STEPS, attempts_per_seed=ATTEMPTS)
        rnd = evaluate(None, waf, max_steps=MAX_STEPS, attempts_per_seed=ATTEMPTS, collect_examples=False)
        held_out = t in TEST_TARGETS
        rows.append({
            "site": t.name, "held_out": held_out, "description": t.description,
            "random": rnd["overall_success_rate"],
            "agent": agent["overall_success_rate"],
            "agent_sqli": agent["success_rate_sqli"],
            "agent_xss": agent["success_rate_xss"],
            "avg_steps": agent["avg_steps_to_bypass"],
        })
        tag = "[unseen]" if held_out else "[train] "
        print(f"  {tag} {t.name:18s} random={rnd['overall_success_rate']:.0%}  "
              f"PPO={agent['overall_success_rate']:.0%} "
              f"(sqli {agent['success_rate_sqli']:.0%}, xss {agent['success_rate_xss']:.0%})")

    with open("results/fleet_metrics.json", "w") as f:
        json.dump(rows, f, indent=2)

    names = [r["site"] + (" *" if r["held_out"] else "") for r in rows]
    cols = ["Random", "PPO overall", "PPO SQLi", "PPO XSS"]
    M = np.array([[r["random"], r["agent"], r["agent_sqli"], r["agent_xss"]] for r in rows]) * 100

    # ---- heatmap ----
    fig, ax = plt.subplots(figsize=(8, 9))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(cols)):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center",
                    color="black", fontsize=9)
    ax.set_title("Evasion rate (%) across the fleet\n(* = site held out of training)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.03, label="bypass rate %")
    plt.tight_layout()
    plt.savefig("results/fleet_heatmap.png", dpi=130)
    plt.close()

    # ---- per-site bars ----
    order = list(range(len(rows)))
    x = np.arange(len(order))
    plt.figure(figsize=(11, 5))
    plt.bar(x - 0.2, [rows[i]["random"] * 100 for i in order], width=0.4, label="Random", color="#bbb")
    plt.bar(x + 0.2, [rows[i]["agent"] * 100 for i in order], width=0.4, label="PPO generalist", color="#2b7")
    plt.xticks(x, names, rotation=45, ha="right")
    plt.ylabel("Bypass rate (%)")
    plt.title("Generalist agent vs. random across 12 simulated sites")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/fleet_bars.png", dpi=130)
    plt.close()

    train_mean = np.mean([r["agent"] for r in rows if not r["held_out"]])
    test_mean = np.mean([r["agent"] for r in rows if r["held_out"]])
    rand_mean = np.mean([r["random"] for r in rows])
    print(f"\nMean PPO bypass — train sites: {train_mean:.1%}, unseen sites: {test_mean:.1%} "
          f"(random overall: {rand_mean:.1%})")
    print("wrote results/fleet_metrics.json + fleet_heatmap.png + fleet_bars.png")


if __name__ == "__main__":
    main()
