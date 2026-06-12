"""
Compare the canonical 19-action agent vs the EXTENDED 23-action agent across the fleet.

Both are generalists trained with domain randomization on the same training sites; the
extended one additionally has 4 newer obfuscations (unicode escape, scientific notation,
keyword-wide comment splitting, uncommon XSS tag/handler vectors). We benchmark both on
every site and report whether the broader action space helps — honestly.

Outputs:
    results/actionspace_comparison.json
    results/actionspace_comparison.png
"""

from __future__ import annotations

import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stable_baselines3 import PPO

from waf_rl.evaluation import evaluate
from waf_rl.targets import ALL_TARGETS, TEST_TARGETS
from waf_rl.mutations import EXTENDED_MUTATIONS, MUTATIONS

ATTEMPTS, MAX_STEPS = 25, 12
NEW_ACTIONS = {"encoding.unicode_escape", "sqli.scientific_notation",
               "sqli.comment_split_all_keywords", "xss.alt_tag_vector"}


def main():
    os.makedirs("results", exist_ok=True)
    base = PPO.load("models/ppo_generalist.zip")
    ext = PPO.load("models/ppo_generalist_ext.zip")

    rows = []
    ext_usage = Counter()
    for t in ALL_TARGETS:
        waf = t.build()
        b = evaluate(base, waf, max_steps=MAX_STEPS, attempts_per_seed=ATTEMPTS, collect_examples=False)
        e = evaluate(ext, waf, max_steps=MAX_STEPS, attempts_per_seed=ATTEMPTS,
                     collect_examples=False, mutations=EXTENDED_MUTATIONS)
        for name, cnt in e["action_usage"].items():
            ext_usage[name] += cnt
        rows.append({
            "site": t.name, "held_out": t in TEST_TARGETS,
            "base": b["overall_success_rate"], "extended": e["overall_success_rate"],
        })
        print(f"  {t.name:18s} base={b['overall_success_rate']:.0%}  extended={e['overall_success_rate']:.0%}")

    base_mean = np.mean([r["base"] for r in rows])
    ext_mean = np.mean([r["extended"] for r in rows])
    base_unseen = np.mean([r["base"] for r in rows if r["held_out"]])
    ext_unseen = np.mean([r["extended"] for r in rows if r["held_out"]])
    new_share = sum(ext_usage[a] for a in NEW_ACTIONS) / max(sum(ext_usage.values()), 1)

    summary = {
        "rows": rows,
        "base_mean": base_mean, "extended_mean": ext_mean,
        "base_unseen_mean": base_unseen, "extended_unseen_mean": ext_unseen,
        "new_action_usage_share": new_share,
        "new_action_counts": {a: ext_usage[a] for a in NEW_ACTIONS},
    }
    with open("results/actionspace_comparison.json", "w") as f:
        json.dump(summary, f, indent=2)

    # grouped bars per site
    names = [r["site"] + (" *" if r["held_out"] else "") for r in rows]
    x = np.arange(len(rows))
    plt.figure(figsize=(11, 5))
    plt.bar(x - 0.2, [r["base"] * 100 for r in rows], 0.4, label="19-action (base)", color="#888")
    plt.bar(x + 0.2, [r["extended"] * 100 for r in rows], 0.4, label="23-action (extended)", color="#2b7")
    plt.xticks(x, names, rotation=45, ha="right")
    plt.ylabel("Bypass rate (%)")
    plt.ylim(0, 105)
    plt.title(f"Action-space ablation across the fleet  "
              f"(mean {base_mean:.0%} -> {ext_mean:.0%}; new moves = {new_share:.0%} of extended's choices)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/actionspace_comparison.png", dpi=130)
    plt.close()

    print(f"\nMean bypass: base {base_mean:.1%} -> extended {ext_mean:.1%}  "
          f"(unseen: {base_unseen:.1%} -> {ext_unseen:.1%})")
    print(f"New actions used {new_share:.1%} of the time by the extended agent.")
    print("wrote results/actionspace_comparison.json + .png")


if __name__ == "__main__":
    main()
