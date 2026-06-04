"""
Transfer validation (Step 6): do the bypasses the agent learned on the MockWAF
ALSO evade the REAL ModSecurity + OWASP CRS?

This is the payoff of the whole project and the strongest single result for the
resume: "X% of agent-discovered bypasses transferred to real ModSecurity+CRS."
It needs only the boolean 403 verdict from the real WAF, so it works out of the box.

Prereqs:
    scripts/run_modsec.sh <paranoia>     # start the real WAF (needs Docker)
Then:
    python scripts/validate_transfer.py --paranoia <same level>
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO

from waf_rl.waf import MockWAF, ModSecurityWAF
from waf_rl.evaluation import evaluate
from waf_rl.payloads import seeds_for


def collect_unique_bypasses(model, pl, max_steps=12, attempts=20):
    """Gather distinct payloads the agent used to bypass the MockWAF at level `pl`."""
    mock = MockWAF(paranoia_level=pl, url_decode=True)
    m = evaluate(model, mock, max_steps=max_steps, attempts_per_seed=attempts, collect_examples=True)
    seen, out = set(), []
    for e in m["examples"]:
        if e["bypass"] not in seen:
            seen.add(e["bypass"])
            out.append(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paranoia", type=int, default=1)
    ap.add_argument("--model", default=None, help="defaults to models/ppo_pl<paranoia>.zip")
    ap.add_argument("--url", default="http://localhost:8080")
    args = ap.parse_args()

    model_path = args.model or f"models/ppo_pl{args.paranoia}.zip"
    if not os.path.exists(model_path):
        print(f"No model at {model_path}. Train it first.")
        return

    real = ModSecurityWAF(base_url=args.url)
    print(f"Checking real ModSecurity at {args.url} ...")
    try:
        ok = real.healthcheck()
    except RuntimeError as e:
        print(e)
        return
    print(f"  healthcheck (benign passes & SQLi blocks): {'OK' if ok else 'UNEXPECTED — continuing'}")

    # Control: are the RAW seed attacks correctly blocked by the real WAF?
    seeds = seeds_for()
    blocked_seeds = sum(real.inspect(p).blocked for p, _ in seeds)
    print(f"  control: real WAF blocks {blocked_seeds}/{len(seeds)} of the raw seed attacks")

    model = PPO.load(model_path)
    bypasses = collect_unique_bypasses(model, args.paranoia)
    print(f"\nReplaying {len(bypasses)} unique agent-discovered bypasses against real ModSecurity ...")

    transferred, rows = 0, []
    for e in bypasses:
        resp = real.inspect(e["bypass"])
        evaded = not resp.blocked
        transferred += evaded
        rows.append({**e, "real_blocked": resp.blocked, "transferred": evaded})

    rate = transferred / len(bypasses) if bypasses else 0.0
    print("\n==================== TRANSFER RESULT ====================")
    print(f"  {transferred}/{len(bypasses)} = {rate:.1%} of MockWAF bypasses ALSO evade real ModSecurity+CRS")
    print(f"  (control: {blocked_seeds}/{len(seeds)} raw seeds correctly blocked)")
    print("========================================================")

    os.makedirs("results", exist_ok=True)
    out = {
        "paranoia": args.paranoia,
        "transfer_rate": rate,
        "transferred": transferred,
        "n_bypasses": len(bypasses),
        "control_blocked_seeds": blocked_seeds,
        "control_total_seeds": len(seeds),
        "rows": rows,
    }
    with open("results/transfer_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("wrote results/transfer_results.json")


if __name__ == "__main__":
    main()
