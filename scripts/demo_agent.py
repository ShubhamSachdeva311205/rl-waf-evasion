"""
Watch the trained agent evade the WAF, one mutation at a time.

This is the best way to *see* what the agent learned: it prints the payload, the
mutation it chose, and the WAF's anomaly score at every step, until it bypasses.

Usage:
    python scripts/demo_agent.py                       # random seeds at PL3
    python scripts/demo_agent.py --paranoia 2
    python scripts/demo_agent.py --payload "' OR 1=1 --" --attack sqli
"""

from __future__ import annotations

import argparse
import os
import sys

# allow running as `python scripts/demo_agent.py` from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO

from waf_rl.env import WafEvasionEnv
from waf_rl.waf import MockWAF
from waf_rl.mutations import MUTATIONS
from waf_rl.payloads import seeds_for


def run_episode(model, waf, seed_payload, attack, max_steps=12):
    env = WafEvasionEnv(waf=waf, max_steps=max_steps, seeds=[(seed_payload, attack)])
    obs, info = env.reset(seed=0)
    start = waf.inspect(seed_payload)
    print(f"\n  SEED [{attack}] {seed_payload!r}")
    print(f"       start: {start}")
    for t in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        mut = MUTATIONS[int(action)].name
        flag = " (reverted: broke attack)" if info.get("invalid_mutation") else ""
        verdict = "PASSED" if not info["blocked"] else f"score={info['score']:.0f}"
        print(f"   step {t+1:2d}: {mut:28s} -> {verdict:>10s}{flag}  {info['payload']!r}")
        if terminated:
            print(f"       >>> BYPASSED in {t+1} step(s): {info['payload']!r}")
            return True
        if truncated:
            break
    print("       (did not bypass within step budget)")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paranoia", type=int, default=3)
    ap.add_argument("--payload", default=None)
    ap.add_argument("--attack", choices=["sqli", "xss"], default="sqli")
    ap.add_argument("--n", type=int, default=4, help="how many random seeds to demo")
    args = ap.parse_args()

    model_path = f"models/ppo_pl{args.paranoia}.zip"
    if not os.path.exists(model_path):
        print(f"No model at {model_path}. Train first:  python train.py --paranoia {args.paranoia}")
        return
    model = PPO.load(model_path)
    waf = MockWAF(paranoia_level=args.paranoia, url_decode=True)
    print(f"Trained agent vs MockWAF (paranoia level {args.paranoia}, URL-decoding on)")

    if args.payload:
        run_episode(model, waf, args.payload, args.attack)
    else:
        for payload, atk in seeds_for()[: args.n]:
            run_episode(model, waf, payload, atk)


if __name__ == "__main__":
    main()
