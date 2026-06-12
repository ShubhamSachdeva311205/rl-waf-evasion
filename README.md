<h1 align="center">🛡️ Autonomous WAF Evasion via Reinforcement Learning</h1>

<p align="center">
  <em>An RL agent that teaches itself to slip web attacks past a Web Application Firewall —
  so the firewall's blind spots can be found and fixed.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="python">
  <img src="https://img.shields.io/badge/RL-PPO%20(Stable--Baselines3)-orange.svg" alt="ppo">
  <img src="https://img.shields.io/badge/env-Gymnasium-green.svg" alt="gym">
  <img src="https://img.shields.io/badge/WAF-ModSecurity%20%2B%20OWASP%20CRS-red.svg" alt="modsec">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey.svg" alt="license">
</p>

> **Defensive security research.** Everything runs locally against a firewall I control. The
> attacks are textbook examples; the goal is to discover and patch evasion gaps. See
> [Ethics & scope](#-ethics--scope).

---

## ✨ TL;DR

A custom **Gymnasium** environment turns "evade the WAF" into a game: the agent mutates a
malicious payload (SQLi/XSS) with semantics-preserving obfuscation, sees the firewall's
**anomaly score**, and is rewarded for getting the attack *through* while it stays a *working*
attack. A **PPO** agent learns this autonomously.

| Result | Number |
|---|---|
| Bypass rate vs. MockWAF (PL1/PL2/PL3) | **100% / 100% / 70%** (random: 60% / 53% / 16%) |
| Generalist across a 12-site fleet | **91%** on training sites, **60%** on *unseen* sites |
| Transfer to **real ModSecurity + CRS** (PL1) | **67%** of bypasses still evade |
| **True exploitation** of a live CRS-protected app (`/login`) | **80%** auth-bypass through real CRS |
| Avg. mutations to bypass | **~1.6–2.0 steps** |

<p align="center">
  <img src="results/fleet_heatmap.png" width="46%" alt="fleet heatmap">
  <img src="results/real_app_bars.png" width="52%" alt="real app exploitation">
</p>

---

## 🧠 The idea in one picture

```mermaid
flowchart LR
    A[PPO Agent] -- "picks a mutation (action)" --> M[Mutation Engine<br/>19 SQLi / XSS / encoding moves]
    M -- "disguised payload" --> W[WAF<br/>MockWAF or real ModSecurity+CRS]
    W -- "anomaly score + verdict" --> R[Reward + Functionality Oracle]
    R -- "reward + observation" --> A
    O[Oracle: still a real attack?] -.gates reward.-> R
```

- **Action space** — 19 semantics-preserving mutations (token-aware via `sqlparse`).
- **Reward** — dense from the anomaly-score drop, big bonus for a valid bypass, penalty for
  breaking the attack, small per-step cost.
- **Oracle** — models the *app's* thorough parsing, so a "bypass" only counts if the payload is
  **still a working attack** (anti-cheating).
- **WAF** — a fast CRS-style `MockWAF` (paranoia levels 1–4) for training; **real
  ModSecurity + OWASP CRS** behind the identical interface for validation.

> **One-line thesis:** the published tool *WAF-A-MoLE* mutates payloads by **random search**;
> here a **learned PPO policy** chooses the best mutation for the current state.

---

## 📊 Results

**Trained agent vs. random baseline, by WAF paranoia level**
<p align="center"><img src="results/bypass_vs_paranoia.png" width="60%" alt="bypass vs paranoia"></p>

The agent discovered human-level tricks on its own — e.g. rewriting `1=1` → `9>1` (dodges the
tautology signature, still true) and stacking URL-encoding until the anomaly score hits 0.
See [`results/example_bypasses.md`](results/example_bypasses.md).

**Generalist across a fleet of 12 simulated sites (3 held out)**
<p align="center"><img src="results/fleet_learning_curve.png" width="55%" alt="fleet learning curve"></p>

**Which mutations the agent learned to favor**
<p align="center"><img src="results/action_usage.png" width="55%" alt="action usage"></p>

**Validated against the real thing.** Bypasses found on the MockWAF were replayed against a real
ModSecurity + OWASP CRS container (control: CRS blocks 15/15 raw attacks). 67% transferred at
PL1. And training *directly* against a live CRS-protected Flask app, the agent reached **80% true
exploitation** of the auth-bypass endpoint — while UNION-exfil and reflected-XSS stayed fully
blocked (a real, nuanced finding about CRS's uneven coverage).

### Extended analyses

**Closing the loop — auto-hardening the WAF.** The discovered bypasses are fed into a rule
synthesizer (`waf_rl/rule_synth.py`) that generates new detection rules. Result: **2 rules
re-block 100% of the agent's bypasses with 0% false positives**, dropping the (static) agent from
100% → 0% — the attacker becomes a firewall-hardener (`defend.py`).

**Algorithm ablation (PPO vs DQN).** Both solve the easy/medium levels; PPO edges DQN on the
hardest. `compare_algos.py`.

**Action-space ablation.** Extending the action space (19 → 23 moves) and retraining lifts mean
fleet bypass **83% → 100%** (unseen sites **60% → 100%**) — the agent discovers a `\uXXXX`
unicode-escape the MockWAF doesn't canonicalize. A vivid reminder that a richer toolset finds gaps
a smaller one can't, and that WAFs must normalize *every* encoding. `compare_actionspace.py`.

<p align="center">
  <img src="results/defense_loop.png" width="32%" alt="defensive loop">
  <img src="results/algo_comparison.png" width="32%" alt="ppo vs dqn">
  <img src="results/actionspace_comparison.png" width="32%" alt="action space ablation">
</p>

---

## 🏗️ Repository layout

```
waf_rl/
  waf/        WAFInterface, MockWAF (anomaly scoring + paranoia), ModSecurityWAF
  mutations/  the action space: sqli.py, xss.py, encoding.py, registry.py
  oracle.py   functionality oracle (anti-cheating)
  env.py      WafEvasionEnv (Gymnasium) — observation, reward, episode loop
  targets.py  fleet of 12 simulated "sites" + domain randomization
  real_env.py / real_targets.py   train against the LIVE ModSecurity-protected app
  rule_synth.py   auto-synthesize WAF rules that re-block discovered bypasses
  evaluation.py, payloads.py
train.py / train_fleet.py / train_real.py / train_dqn.py   training entry points
evaluate.py / benchmark.py                  metrics + plots -> results/
defend.py / compare_algos.py / compare_actionspace.py      extended analyses
scripts/
  demo_agent.py          watch the agent bypass, step by step
  run_modsec.sh / run_apps.sh   bring up real ModSecurity (Docker)
  validate_transfer.py / validate_real_apps.py   real-WAF validation
webapps/vulnshop/   intentionally-vulnerable Flask app (research only)
docker/             compose files for the real WAF + app
```

📚 **Docs:** [`DEEP_DIVE.md`](DEEP_DIVE.md) (every formula & function explained) ·
[`RESEARCH_NOTES.md`](RESEARCH_NOTES.md) (literature review) ·
[`PROJECT_GUIDE.html`](PROJECT_GUIDE.html) (plain-English intro).

---

## 🚀 Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scratch_waf_demo.py                  # see the WAF score payloads
python scripts/demo_agent.py --paranoia 3   # watch the trained agent evade it
python evaluate.py                          # regenerate per-PL metrics + plots
python benchmark.py                         # fleet heatmap across 12 sites
```

**Validate against real ModSecurity (needs Docker running — `open -a Docker`):**
```bash
scripts/run_modsec.sh 1 && python scripts/validate_transfer.py --paranoia 1   # transfer test
scripts/run_apps.sh 1   && python scripts/validate_real_apps.py --paranoia 1  # true exploitation
```

**Retrain from scratch:**
```bash
python train.py --paranoia 3 --timesteps 150000     # one paranoia level
python train_fleet.py --timesteps 400000            # generalist across the fleet
python train_real.py --timesteps 50000              # against the live stack (Docker up)
```

---

## 🔬 How it works (short version)

1. **Anomaly scoring makes it learnable.** CRS doesn't just say yes/no — it sums rule severities
   into a score and blocks at a threshold. That score gives a *dense* signal: as the agent
   mutates and the score falls, it gets rewarded, so it can climb toward a bypass instead of
   searching blindly.
2. **Semantics-preservation by construction.** Mutations act on SQL *tokens* (`sqlparse`), so the
   database parses the query identically while the WAF's regex misses it.
3. **The oracle stops cheating.** It decodes/normalizes like the *app* and checks the attack
   survives — bypasses live in the gap between the WAF's shallow parsing and the app's thorough
   parsing.
4. **Generalization via domain randomization.** Training across many site policies yields a
   policy that works on firewalls it never saw.

Full math (MDP, reward shaping, PPO's clipped objective, GAE) is in
[`DEEP_DIVE.md`](DEEP_DIVE.md).

---

## ⚖️ Ethics & scope

This is **defensive** research and runs **only** against firewalls/apps I own and control
locally. The payloads (`' OR 1=1`, `<script>…`) are textbook examples from any security course.
Finding how attacks bypass a firewall is how defenders harden it (red-teaming / adversarial
testing), and there are published papers doing exactly this against ModSecurity. **Using a tool
like this against systems you don't own or have written permission to test is illegal — don't.**
The intentionally-vulnerable `webapps/vulnshop` app must never be deployed.

## 📄 License

MIT — see [`LICENSE`](LICENSE).
