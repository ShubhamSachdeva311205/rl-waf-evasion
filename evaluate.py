"""
Evaluate trained agents and produce the project's headline results + plots.

For each paranoia level with a trained model, it compares the PPO agent against the
random-action baseline on the same WAF, then writes:
    results/metrics.json            - all numbers
    results/bypass_vs_paranoia.png  - trained vs random, per paranoia level
    results/learning_curves.png     - bypass rate over training (from runs/*.csv)
    results/action_usage.png        - which mutations the agent learned to favor
    results/example_bypasses.md     - human-readable sample bypasses discovered

Usage:
    python evaluate.py
"""

from __future__ import annotations

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from waf_rl.waf import MockWAF
from waf_rl.evaluation import evaluate

PARANOIA_LEVELS = [1, 2, 3]
MAX_STEPS = 12
ATTEMPTS = 30


def main():
    os.makedirs("results", exist_ok=True)
    results = {}

    for pl in PARANOIA_LEVELS:
        model_path = f"models/ppo_pl{pl}.zip"
        if not os.path.exists(model_path):
            print(f"(skip PL{pl}: no model at {model_path})")
            continue
        waf = MockWAF(paranoia_level=pl, url_decode=True)
        model = PPO.load(model_path)
        print(f"Evaluating PL{pl} ...")
        trained = evaluate(model, waf, max_steps=MAX_STEPS, attempts_per_seed=ATTEMPTS)
        random_m = evaluate(None, waf, max_steps=MAX_STEPS, attempts_per_seed=ATTEMPTS,
                            collect_examples=False)
        results[pl] = {"trained": trained, "random": random_m}
        print(f"  PL{pl}: trained={trained['overall_success_rate']:.1%} "
              f"(sqli={trained['success_rate_sqli']:.0%}, xss={trained['success_rate_xss']:.0%}, "
              f"~{trained['avg_steps_to_bypass']:.1f} steps)  vs  random={random_m['overall_success_rate']:.1%}")

    if not results:
        print("No trained models found. Run train.py first.")
        return

    # ---- save raw metrics ----
    with open("results/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- plot 1: trained vs random per paranoia level ----
    pls = sorted(results)
    trained_rates = [results[p]["trained"]["overall_success_rate"] for p in pls]
    random_rates = [results[p]["random"]["overall_success_rate"] for p in pls]
    x = range(len(pls))
    plt.figure(figsize=(7, 4.5))
    plt.bar([i - 0.2 for i in x], [r * 100 for r in random_rates], width=0.4, label="Random baseline", color="#bbb")
    plt.bar([i + 0.2 for i in x], [r * 100 for r in trained_rates], width=0.4, label="PPO agent", color="#2b7")
    for i, r in zip(x, trained_rates):
        plt.text(i + 0.2, r * 100 + 1, f"{r:.0%}", ha="center", fontsize=9)
    plt.xticks(list(x), [f"PL{p}" for p in pls])
    plt.ylabel("Bypass rate (%)")
    plt.xlabel("WAF paranoia level (higher = stricter)")
    plt.title("WAF evasion: trained PPO agent vs. random baseline")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/bypass_vs_paranoia.png", dpi=130)
    plt.close()

    # ---- plot 2: learning curves ----
    plt.figure(figsize=(7, 4.5))
    plotted = False
    for p in pls:
        path = f"runs/curve_pl{p}.csv"
        if not os.path.exists(path):
            continue
        ts, sr = [], []
        with open(path) as f:
            for row in csv.DictReader(f):
                ts.append(int(row["timestep"]))
                sr.append(float(row["success_rate"]) * 100)
        if ts:
            plt.plot(ts, sr, marker="o", label=f"PL{p}")
            plotted = True
    if plotted:
        plt.xlabel("Training timesteps")
        plt.ylabel("Bypass rate (%)")
        plt.title("Learning curve: the agent improves with training")
        plt.ylim(0, 105)
        plt.legend()
        plt.tight_layout()
        plt.savefig("results/learning_curves.png", dpi=130)
    plt.close()

    # ---- plot 3: action usage for the hardest trained level ----
    top = max(pls)
    usage = results[top]["trained"]["action_usage"]
    items = sorted(usage.items(), key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = {"sqli": "#2b7", "xss": "#c63", "enco": "#36c"}
    bar_colors = [colors.get(n[:4], "#888") for n in names]
    plt.figure(figsize=(8, 6))
    plt.barh(names[::-1], vals[::-1], color=bar_colors[::-1])
    plt.xlabel("Times chosen by the trained agent")
    plt.title(f"Mutation usage learned by PPO (PL{top})")
    plt.tight_layout()
    plt.savefig("results/action_usage.png", dpi=130)
    plt.close()

    # ---- example bypasses (markdown) ----
    with open("results/example_bypasses.md", "w") as f:
        f.write("# Example bypasses discovered by the PPO agent\n\n")
        for p in pls:
            all_ex = results[p]["trained"]["examples"]
            sqli_ex = [e for e in all_ex if e["attack"] == "sqli"][:5]
            xss_ex = [e for e in all_ex if e["attack"] == "xss"][:5]
            ex = sqli_ex + xss_ex
            if not ex:
                continue
            f.write(f"## Paranoia level {p}\n\n")
            f.write("| Attack | Original seed | Discovered bypass | Steps | Final score |\n")
            f.write("|---|---|---|---|---|\n")
            for e in ex:
                bypass = e["bypass"].replace("|", "\\|").replace("\n", "\\n")
                seed = e["seed"].replace("|", "\\|")
                f.write(f"| {e['attack']} | `{seed}` | `{bypass}` | {e['steps']} | {e['final_score']:.0f} |\n")
            f.write("\n")

    print("\nWrote results/metrics.json and plots + results/example_bypasses.md")


if __name__ == "__main__":
    main()
