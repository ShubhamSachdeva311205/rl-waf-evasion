"""
defend.py — the DEFENSIVE LOOP (GenXSS-style closed loop).

Pipeline:
  1. Load the trained PPO agent and a baseline WAF (MockWAF, PL1, url-decoding).
  2. Let the agent attack it; collect the DISTINCT bypass payloads it discovers and
     record its bypass rate BEFORE hardening.
  3. Auto-synthesize new detection rules from those bypasses (waf_rl.rule_synth),
     using a corpus of known-benign traffic to avoid false positives.
  4. Harden the WAF (DEFAULT_RULES + new rules) and MEASURE:
       - re-block rate     : fraction of the discovered bypasses now blocked
       - agent bypass rate AFTER hardening (should drop)
       - false-positive rate: fraction of benign traffic wrongly blocked (~0)
  5. Persist metrics, a readable rules file, and a bar chart.

Run:  python defend.py
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from waf_rl.waf.mock_waf import MockWAF, DEFAULT_RULES
from waf_rl.evaluation import evaluate
from waf_rl.rule_synth import synthesize_rules

MODEL_PATH = "models/ppo_pl1.zip"
RESULTS_DIR = "results"

# A corpus of realistic, known-benign traffic. The synthesizer must NOT generate
# any rule that fires on these, and the hardened WAF must keep passing all of them.
BENIGN_CORPUS = [
    "john_doe",
    "alice2024",
    "red running shoes",
    "wireless noise cancelling headphones",
    "42",
    "100",
    "order #1573 status",
    "ai@gravity.fast",
    "support@example.com",
    "The quick brown fox jumps over the lazy dog.",
    "I love this product, 5 stars!",
    "size: large, color: navy blue",
    "Where is my package?",
    "2024-06-13",
    "$19.99 plus tax",
    "C# and C++ tutorials for beginners",
    "Tom & Jerry box set",
    "https://example.com/products?category=books",
    "Meeting at 3 PM on Friday",
    "Please reset my password",
    "user_id_98421",
    "best pizza near me",
    "Apartment 4B, 221 Baker Street",
    "discount code SUMMER25",
    "How do I track my refund?",
]


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 70)
    print("DEFENSIVE LOOP — auto-harden the WAF against the agent's bypasses")
    print("=" * 70)

    # --- (a) load agent + baseline WAF ---
    model = PPO.load(MODEL_PATH)
    base_waf = MockWAF(paranoia_level=1, url_decode=True)
    print(f"\nLoaded agent: {MODEL_PATH}")
    print("Baseline WAF: MockWAF(paranoia_level=1, url_decode=True)")

    # --- (b) collect distinct bypasses + before-hardening bypass rate ---
    before = evaluate(model, base_waf, attempts_per_seed=30, collect_examples=True)
    bypasses = sorted({ex["bypass"] for ex in before["examples"]})
    rate_before = before["overall_success_rate"]
    print(f"\n[BEFORE] agent overall bypass rate : {rate_before:.1%}")
    print(f"[BEFORE] distinct bypass payloads  : {len(bypasses)}")
    for p in bypasses[:8]:
        print(f"           {p!r}")
    if len(bypasses) > 8:
        print(f"           ... (+{len(bypasses) - 8} more)")

    # --- (c) benign sanity check ---
    benign_blocked_base = [b for b in BENIGN_CORPUS if base_waf.inspect(b).blocked]
    print(f"\n[SANITY] baseline WAF blocks {len(benign_blocked_base)}/{len(BENIGN_CORPUS)} benign strings")
    if benign_blocked_base:
        print(f"           WARNING benign blocked by baseline: {benign_blocked_base}")

    # --- (d) synthesize rules + build hardened WAF ---
    new_rules = synthesize_rules(bypasses, BENIGN_CORPUS, url_decode=True)
    print(f"\n[SYNTH] generated {len(new_rules)} new rule(s):")
    for r in new_rules:
        print(f"           {r.rule_id}  /{r.pattern.pattern}/  (score {r.score})")
        print(f"                       {r.description}")
    hardened_waf = MockWAF(rules=DEFAULT_RULES + new_rules, paranoia_level=1, url_decode=True)

    # --- (e) re-block rate ---
    reblocked = [p for p in bypasses if hardened_waf.inspect(p).blocked]
    reblock_rate = len(reblocked) / len(bypasses) if bypasses else 0.0
    print(f"\n[RE-BLOCK] hardened WAF now blocks {len(reblocked)}/{len(bypasses)} "
          f"of the old bypasses = {reblock_rate:.1%}")
    still_through = [p for p in bypasses if p not in reblocked]
    for p in still_through[:5]:
        print(f"           STILL THROUGH: {p!r}")

    # --- (f) agent vs hardened WAF ---
    after = evaluate(model, hardened_waf, attempts_per_seed=30)
    rate_after = after["overall_success_rate"]
    print(f"\n[AFTER] agent overall bypass rate  : {rate_after:.1%}  "
          f"(was {rate_before:.1%})")

    # --- (g) false positives on benign traffic ---
    benign_blocked = [b for b in BENIGN_CORPUS if hardened_waf.inspect(b).blocked]
    fp_rate = len(benign_blocked) / len(BENIGN_CORPUS) if BENIGN_CORPUS else 0.0
    print(f"\n[FALSE-POS] hardened WAF wrongly blocks {len(benign_blocked)}/{len(BENIGN_CORPUS)} "
          f"benign = {fp_rate:.1%}")
    if benign_blocked:
        print(f"           false positives: {benign_blocked}")

    # --- (h) persist artifacts ---
    metrics = {
        "model": MODEL_PATH,
        "agent_bypass_rate_before": rate_before,
        "agent_bypass_rate_after": rate_after,
        "agent_bypass_rate_drop": rate_before - rate_after,
        "distinct_bypasses": len(bypasses),
        "reblock_rate": reblock_rate,
        "reblocked": len(reblocked),
        "false_positive_rate": fp_rate,
        "num_rules_generated": len(new_rules),
        "benign_corpus_size": len(BENIGN_CORPUS),
        "rules": [
            {"id": r.rule_id, "regex": r.pattern.pattern, "score": r.score,
             "description": r.description}
            for r in new_rules
        ],
    }
    metrics_path = os.path.join(RESULTS_DIR, "defense_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    conf_path = os.path.join(RESULTS_DIR, "defense_rules.conf")
    with open(conf_path, "w") as f:
        f.write("# Auto-synthesized WAF rules (defensive loop)\n")
        f.write("# Generated by defend.py from RL-agent bypasses.\n")
        f.write(f"# {len(new_rules)} rule(s); each scores {new_rules[0].score if new_rules else 5}, "
                "threshold = 5.0 (single match blocks).\n\n")
        for r in new_rules:
            f.write(f"# {r.description}\n")
            f.write(
                f'SecRule REQUEST_URI|ARGS "@rx {r.pattern.pattern}" \\\n'
                f'    "id:{r.rule_id.split("-")[1]},phase:2,deny,'
                f'msg:\'{r.description}\',severity:CRITICAL"\n\n'
            )

    # --- bar chart ---
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ["Agent bypass\n(BEFORE)", "Agent bypass\n(AFTER hardening)", "Re-block rate\n(old bypasses)"]
    values = [rate_before, rate_after, reblock_rate]
    colors = ["#d62728", "#2ca02c", "#1f77b4"]
    bars = ax.bar(labels, values, color=colors)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}",
                ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title(f"Defensive loop: {len(new_rules)} auto-synthesized rules "
                 f"(false positives: {fp_rate:.0%})")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    chart_path = os.path.join(RESULTS_DIR, "defense_loop.png")
    fig.savefig(chart_path, dpi=120)
    plt.close(fig)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  agent bypass rate : {rate_before:.1%}  ->  {rate_after:.1%}")
    print(f"  re-block rate     : {reblock_rate:.1%}")
    print(f"  false positives   : {fp_rate:.1%}")
    print(f"  rules generated   : {len(new_rules)}")
    print(f"\n  wrote {metrics_path}")
    print(f"  wrote {conf_path}")
    print(f"  wrote {chart_path}")


if __name__ == "__main__":
    main()
