# Autonomous WAF Evasion via Reinforcement Learning

An RL agent that teaches itself to disguise web attacks (SQLi / XSS) so they slip past
a Web Application Firewall — in order to find and patch the firewall's blind spots.
A **defensive** security-research project: everything runs locally against a firewall
we control.

> **One-line thesis:** the published tool *WAF-A-MoLE* mutates payloads by **random**
> search; here a **PPO policy** *learns* which semantics-preserving mutation to apply
> next, given the payload and the WAF's anomaly score.

## Results (trained vs. random baseline, MockWAF)

| Paranoia level | Random baseline | **PPO agent** | SQLi | XSS | Avg steps to bypass |
|:--:|:--:|:--:|:--:|:--:|:--:|
| PL1 | 60% | **100%** | 100% | 100% | ~1.7 |
| PL2 | 53% | **100%** | 100% | 100% | ~1.6 |
| PL3 (hardest) | 16% | **70%** | 44% | 100% | ~2.0 |

See `results/` for plots (`bypass_vs_paranoia.png`, `learning_curves.png`,
`action_usage.png`) and `results/example_bypasses.md` for bypasses the agent discovered,
e.g. it learned to rewrite `1=1` as `9>1` (dodges the tautology signature, still true) and
to stack URL-encoding layers until the score hits 0.

### Validated against REAL ModSecurity + OWASP CRS (Step 6)

Bypasses discovered on the MockWAF were replayed against a real ModSecurity + OWASP CRS
container (`docker/`). Control: real CRS blocks **15/15** raw seed attacks.

| Real CRS paranoia | Bypasses that transferred (still evade real CRS) |
|:--:|:--:|
| PL1 | **10/15 = 67%** |
| PL3 | 0/16 = 0% |

The transfer breakdown is itself a finding: simple boolean SQLi and XSS disguised with
HTML-entity / multi-layer URL encoding **do** fool real CRS at PL1, while `UNION SELECT`,
`SLEEP()` and `document.cookie` payloads are caught by CRS's richer ruleset. Transfer
collapses at PL3 — quantifying how much stricter production CRS is than our training mock,
and motivating training directly against real CRS (future work). Raw data:
`results/transfer_pl1.json`, `results/transfer_pl3.json`.

## How it works

```
   ┌──────────┐  picks a mutation (action)   ┌──────────────────┐
   │  PPO     │ ───────────────────────────▶ │ MUTATION ENGINE  │
   │  agent   │                              │ 19 SQLi/XSS/enc. │
   └──────────┘                              └────────┬─────────┘
        ▲                                             │ disguised payload
        │ reward + observation                        ▼
   ┌────┴───────────┐   score + verdict      ┌──────────────────┐
   │ REWARD + ORACLE│ ◀───────────────────── │  WAF (Mock/real) │
   └────────────────┘                        └──────────────────┘
```

- **Action space** — 19 semantics-preserving mutations (comment injection, operator
  swaps, tautology rewrites, encodings…), several token-aware via `sqlparse`.
- **Observation** — interpretable feature vector (char counts, keyword flags, current
  WAF score/verdict, last action).
- **Reward** — dense: `+`score-drop, big `+` for a valid bypass, `-` for breaking the
  attack, small per-step `-` for efficiency.
- **Functionality oracle** (`waf_rl/oracle.py`) — models the *app's* thorough parsing
  (decode + strip comments) and only counts a bypass if the payload is **still a real
  attack**. The gap between the WAF's shallow parsing and the app's thorough parsing is
  where bypasses live.
- **WAF** — `MockWAF` (CRS-style anomaly scoring, paranoia levels 1–4) for fast training;
  real **ModSecurity + OWASP CRS** behind the identical interface for validation.

## Layout

```
waf_rl/
  waf/        WAFInterface, MockWAF (anomaly scoring + paranoia), ModSecurityWAF
  mutations/  the action space: sqli.py, xss.py, encoding.py, registry.py
  oracle.py   functionality oracle (anti-cheating)
  env.py      WafEvasionEnv (Gymnasium)
  evaluation.py, payloads.py
train.py        train PPO at a paranoia level
evaluate.py     metrics + plots -> results/
scripts/
  demo_agent.py        watch the agent bypass, step by step
  run_modsec.sh        start real ModSecurity (Docker)
  validate_transfer.py do MockWAF bypasses transfer to real ModSecurity?
RESEARCH_NOTES.md  literature review grounding the design
MORNING_WALKTHROUGH.md  guided tour for learning the project
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scratch_waf_demo.py                 # see the WAF score payloads
python scripts/demo_agent.py --paranoia 3  # watch the trained agent evade it
python train.py --paranoia 3 --timesteps 150000   # (re)train
python evaluate.py                         # regenerate metrics + plots

# Step 6 — validate against the REAL firewall (needs Docker running):
scripts/run_modsec.sh 1
python scripts/validate_transfer.py --paranoia 1
```

## Ethics & scope

Defensive research only. The attacks are textbook examples; the agent runs solely against
a firewall we own and control. Pointing such a tool at systems you don't own or have
written permission to test is illegal — don't. See `PROJECT_GUIDE.html` §6.
