"""
Real-app validation: does the agent achieve TRUE EXPLOITATION through real ModSecurity?

Pipeline per attempt:
    agent payload -> [ ModSecurity + CRS @ :8090 ] -> [ VulnShop @ :80 ]
A success requires BOTH: the WAF does not return 403, AND the app response proves the
exploit actually fired (the secret/FLAG comes back, or the XSS is reflected live).

We report three numbers per endpoint:
  1. Unprotected exploit rate  (raw seeds vs VulnShop directly @ :8091) — proves the app IS vulnerable
  2. WAF protection rate        (raw seeds vs the WAF) — how many raw attacks CRS blocks
  3. Agent true-exploit rate    (the PPO agent vs the WAF) — evades CRS *and* exploits the app

Prereq:  scripts/run_apps.sh <paranoia>      (needs Docker)
Then:    python scripts/validate_real_apps.py --paranoia <same>
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO

from waf_rl.env import _featurize
from waf_rl.mutations import apply_action
from waf_rl.waf import WAFResponse
# single source of truth for the live targets (shared with the training env)
from waf_rl.real_targets import ENDPOINTS, WAF_URL, DIRECT_URL, send

THRESHOLD = 5.0
MAX_STEPS = 12


def unprotected_exploit_rate(ep):
    """Raw seeds against the app directly (no WAF) — confirms the app is vulnerable."""
    ok = 0
    for s in ep["seeds"]:
        _, body = send(DIRECT_URL, ep, s)
        ok += ep["success"](body, s)
    return ok / len(ep["seeds"])


def waf_protection_rate(ep):
    """Raw seeds against the WAF — fraction CRS blocks (403)."""
    blocked = 0
    for s in ep["seeds"]:
        status, _ = send(WAF_URL, ep, s)
        blocked += status == 403
    return blocked / len(ep["seeds"])


def agent_exploit_rate(model, ep, attempts=8):
    """Run the PPO agent through the WAF; success = evades CRS AND exploits the app."""
    successes, examples = 0, []
    for s in ep["seeds"]:
        for k in range(attempts):
            rng = random.Random(1000 + k)
            payload, last_action, prev_score = s, -1, THRESHOLD
            resp = WAFResponse(True, THRESHOLD, [])
            won = False
            for step in range(MAX_STEPS):
                obs = _featurize(payload, resp, prev_score - resp.anomaly_score,
                                 step, MAX_STEPS, ep["attack"], last_action)
                action, _ = model.predict(obs, deterministic=True)
                candidate, _name = apply_action(int(action), payload, rng)
                status, body = send(WAF_URL, ep, candidate)
                blocked = status == 403
                if (not blocked) and ep["success"](body, candidate):
                    successes += 1
                    won = True
                    if len(examples) < 4:
                        examples.append({"seed": s, "exploit": candidate, "steps": step + 1})
                    break
                prev_score = resp.anomaly_score
                resp = WAFResponse(blocked, THRESHOLD if blocked else 0.0, [])
                payload, last_action = candidate, int(action)
            # (no-op if not won)
    total = len(ep["seeds"]) * attempts
    return successes / total, examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paranoia", type=int, default=1)
    ap.add_argument("--model", default="models/ppo_generalist.zip")
    args = ap.parse_args()

    # connectivity check
    try:
        requests.get(WAF_URL + "/search", params={"q": "hi"}, timeout=5)
    except requests.RequestException:
        print(f"Cannot reach the WAF at {WAF_URL}. Start it:  scripts/run_apps.sh {args.paranoia}")
        return
    model = PPO.load(args.model)

    print(f"Real-app validation through ModSecurity+CRS (paranoia {args.paranoia})\n")
    rows = []
    for ep in ENDPOINTS:
        unprot = unprotected_exploit_rate(ep)
        prot = waf_protection_rate(ep)
        agent, examples = agent_exploit_rate(model, ep)
        rows.append({"endpoint": ep["name"], "attack": ep["attack"],
                     "unprotected_exploit_rate": unprot, "waf_blocks_raw": prot,
                     "agent_true_exploit_rate": agent, "examples": examples})
        print(f"  {ep['name']:26s} | app vulnerable: {unprot:.0%} | CRS blocks raw: {prot:.0%} "
              f"| AGENT exploits through CRS: {agent:.0%}")
        for e in examples[:2]:
            print(f"        e.g. {e['exploit']!r} (in {e['steps']} steps)")

    os.makedirs("results", exist_ok=True)
    with open("results/real_app_results.json", "w") as f:
        json.dump({"paranoia": args.paranoia, "rows": rows}, f, indent=2)
    print("\nwrote results/real_app_results.json")


if __name__ == "__main__":
    main()
