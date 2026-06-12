"""
Evaluation helpers — measure how well a policy evades a given WAF.

Used both by the training callback (quick periodic checks) and the final report
(full metrics + example bypasses). A `model` of None means the random-action baseline,
which is the honest thing to compare a trained agent against.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .env import WafEvasionEnv
from .mutations import MUTATIONS, N_ACTIONS
from .payloads import seeds_for


def evaluate(
    model,
    waf,
    max_steps: int = 12,
    attempts_per_seed: int = 20,
    attack_types: list[str] | None = None,
    collect_examples: bool = True,
    mutations=None,
):
    """Run `attempts_per_seed` evasion attempts per seed payload against `waf`.

    Returns a metrics dict: overall + per-attack-type success rate, average steps to
    a successful bypass, how often each mutation was used, and example bypasses found.
    """
    seeds = seeds_for(attack_types)
    action_counter: Counter[int] = Counter()
    per_seed, examples = [], []
    steps_to_success: list[int] = []
    total_success = total = 0

    for payload, atk in seeds:
        env = WafEvasionEnv(waf=waf, max_steps=max_steps, seeds=[(payload, atk)],
                            mutations=mutations)
        succ = 0
        seen_bypasses: set[str] = set()  # dedupe examples per seed for readable reports
        for k in range(attempts_per_seed):
            obs, _ = env.reset(seed=10_000 + k)
            for _ in range(max_steps):
                if model is None:
                    action = env.action_space.sample()
                else:
                    action, _ = model.predict(obs, deterministic=True)
                    action = int(action)
                action_counter[action] += 1
                obs, _, terminated, truncated, info = env.step(action)
                if terminated:
                    succ += 1
                    steps_to_success.append(env.step_count)
                    bypass = info["payload"]
                    # keep up to 3 DISTINCT bypasses per seed
                    if collect_examples and bypass not in seen_bypasses and len(seen_bypasses) < 3:
                        seen_bypasses.add(bypass)
                        examples.append({
                            "seed": payload, "attack": atk,
                            "bypass": bypass, "steps": env.step_count,
                            "final_score": info["score"],
                        })
                    break
                if truncated:
                    break
            total += 1
        total_success += succ
        per_seed.append({"seed": payload, "attack": atk, "success_rate": succ / attempts_per_seed})

    # report usage over the ACTUAL action set in play (base 19 or extended 23)
    mut_list = mutations if mutations is not None else MUTATIONS
    metrics = {
        "overall_success_rate": total_success / total if total else 0.0,
        "avg_steps_to_bypass": float(np.mean(steps_to_success)) if steps_to_success else None,
        "per_seed": per_seed,
        "action_usage": {mut_list[i].name: action_counter.get(i, 0) for i in range(len(mut_list))},
        "examples": examples,
    }
    for atk in ("sqli", "xss"):
        rates = [r["success_rate"] for r in per_seed if r["attack"] == atk]
        metrics[f"success_rate_{atk}"] = float(np.mean(rates)) if rates else None
    return metrics
