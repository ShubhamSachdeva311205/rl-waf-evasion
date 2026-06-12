# Deep Dive — every concept, formula, and design decision

This document explains the project exhaustively: the math, every function, and *why* each
choice was made. It assumes you know basic Python and some RL vocabulary; it explains the
web-security and the RL-algorithm details from the ground up. Read `README.md` first for
the high-level picture.

**Table of contents**
1. [Problem & threat model](#1-problem--threat-model)
2. [The RL formulation (MDP)](#2-the-rl-formulation-mdp)
3. [The WAF and anomaly scoring](#3-the-waf-and-anomaly-scoring)
4. [The action space (mutations)](#4-the-action-space-mutations)
5. [The observation (featurization)](#5-the-observation-featurization)
6. [The reward function](#6-the-reward-function)
7. [The functionality oracle](#7-the-functionality-oracle)
8. [PPO, the learning algorithm, in depth](#8-ppo-the-learning-algorithm-in-depth)
9. [Training setup & hyperparameters](#9-training-setup--hyperparameters)
10. [Evaluation methodology & metrics](#10-evaluation-methodology--metrics)
11. [The simulated fleet & generalization](#11-the-simulated-fleet--generalization)
12. [Real apps & true exploitation](#12-real-apps--true-exploitation)
13. [Two deep lessons: bypass≠exploit, and reward hacking](#13-two-deep-lessons)
14. [Extended analyses: defense loop, DQN ablation, action-space ablation](#14-extended-analyses)
15. [Limitations & future work](#15-limitations--future-work)
16. [Glossary](#16-glossary)

---

## 1. Problem & threat model

A **Web Application Firewall (WAF)** inspects HTTP requests and blocks those that look like
attacks. We study a **defensive red-teaming** question: *can an agent automatically discover
inputs that keep an attack working but slip past the WAF?* Finding those gaps is how you fix
them. Everything runs locally against a WAF we control.

**Threat model.** The agent starts from a known-malicious payload (e.g. `' OR 1=1 --`) and may
apply **semantics-preserving transformations** ("mutations"). It observes the WAF's reaction
and must drive the request to *allowed* while the payload remains a working attack. This is
exactly the setting of WAF-A-MoLE (Demetrio et al., 2020), except WAF-A-MoLE chooses mutations
by **random/guided search**; we replace that with a **learned policy** (see `RESEARCH_NOTES.md`).

---

## 2. The RL formulation (MDP)

We model evasion as a **Markov Decision Process** $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$:

- **State** $s \in \mathcal{S}$: the current payload plus the WAF's latest verdict, encoded as a
  fixed-length real vector $\phi(s) \in \mathbb{R}^{48}$ (Section 5).
- **Action** $a \in \mathcal{A}$: choose one of $N=19$ mutations. $\mathcal{A} = \{0,\dots,18\}$,
  a discrete space (Section 4).
- **Transition** $P(s' \mid s, a)$: apply mutation $a$ to the payload, re-query the WAF; the
  next state reflects the mutated payload + new verdict. Transitions are *stochastic* because
  several mutations sample internally (e.g. which whitespace char to use).
- **Reward** $R(s,a,s') \in \mathbb{R}$: dense shaping from the anomaly-score drop, a large
  bonus for a valid bypass, a penalty for breaking the attack, a per-step cost (Section 6).
- **Discount** $\gamma = 0.99$: future reward is worth $\gamma^t$ after $t$ steps. Near 1 because
  a bypass may take several mutations and we want the agent to value it almost fully.

An **episode** starts from a seed attack and runs until a valid bypass (*terminated*) or a step
budget $T{=}12$ (*truncated*). The agent's goal is to learn a **policy** $\pi_\theta(a \mid s)$
(a neural network with parameters $\theta$) maximizing the expected discounted return

$$ J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[ \sum_{t=0}^{T} \gamma^t \, r_t \right], $$

where $\tau = (s_0, a_0, r_0, s_1, \dots)$ is a trajectory sampled by following $\pi_\theta$.

Why an MDP fits: the optimal next mutation depends on the *current* payload/score, not the full
history — the state captures what matters (a Markov assumption that holds well here because we
fold the last action and current score into the state).

---

## 3. The WAF and anomaly scoring

**Code:** `waf_rl/waf/base.py`, `waf_rl/waf/mock_waf.py`.

Real ModSecurity + OWASP CRS runs in **anomaly scoring mode**. Each rule $k$ that matches a
(normalized) request contributes a severity score $c_k$. The total inbound score is

$$ \mathrm{score}(x) = \sum_{k \,:\, \text{rule}_k \text{ matches } \nu(x)} c_k , $$

and the request is **blocked** iff $\mathrm{score}(x) \ge \tau$ (threshold, default $\tau=5$).
Here $\nu(\cdot)$ is the WAF's **normalization/transformation** (e.g. lowercase, URL-decode),
applied *before* the rules see the input. CRS severities map to
$c_k \in \{2,3,4,5\}$ for NOTICE/WARNING/ERROR/CRITICAL — we verified this in WAF-A-MoLE's
`modsec_wrapper.py` and mirror it exactly in `MockWAF`.

**Why anomaly scoring matters for learning.** A pure yes/no firewall gives a *sparse, flat*
signal — you only know success at the very end. Anomaly scoring exposes a **smooth surrogate**:
a payload scoring 25 is "more caught" than one scoring 6. The drop in score as the agent
mutates is the **dense reward** (Section 6) that makes learning tractable rather than a
needle-in-a-haystack search.

**Paranoia levels.** CRS groups rules into paranoia levels (PL) 1–4; higher PL activates
stricter (and noisier) rules. In `MockWAF`, each `Rule` has a `paranoia` field and is active iff
`rule.paranoia <= paranoia_level`. We added PL2/PL3 rules that specifically detect *evasions*
(inline comments `/**/`, alternate operators `||`, hex literals, percent-encoding), so higher PL
is genuinely harder — and we can report **evasion rate as a function of PL**.

`MockWAF.inspect()` returns a `WAFResponse(blocked, anomaly_score, matched_rules)`. The real
`ModSecurityWAF` (over HTTP) returns the same type, so nothing downstream changes — this is the
**dependency-inversion** that lets us train on the fast mock and validate on the real thing.

---

## 4. The action space (mutations)

**Code:** `waf_rl/mutations/{encoding,sqli,xss}.py`, registered in `registry.py`.

The agent's $N{=}19$ actions are payload transformations. Each has signature
`fn(payload: str, rng: random.Random) -> str`. They fall in three families:

**Encoding (generic).**
- `url_encode_special` / `url_encode_all`: percent-encode characters, e.g. `<` → `%3C`. Defeats
  a regex looking for the literal byte — *unless* the WAF URL-decodes first.
- `double_url_encode`: encode twice (`<` → `%253C`); defeats WAFs that decode exactly once.
- `html_entity_encode`: `<` → `&#60;`; a browser decodes it, so it stays live for XSS.
- `mixed_case`: random char casing; weak vs. WAFs that lowercase.

**SQLi (token-aware via `sqlparse`).** The semantics-preservation trick is to mutate at the SQL
*token* level so the database parses the query identically:
- `operator_swap`: `OR`↔`||`, `=`↔`LIKE`, `!=`↔`<>` — equivalent operators.
- `random_case`: recase **keyword tokens only** (SQL keywords are case-insensitive).
- `logical_invariant`: append `AND <true>` / `OR <false>` after a tautology (truth unchanged).
- `change_tautologies`: `1=1` → `9>1` / `'x'='x'` — different text, same truth value.
- `swap_int_repr`: `1` → `0x1` / `(SELECT 1)` — equal integers, new spelling.
- `inline_comment_spaces`: spaces → `/**/` (a comment is whitespace to the DB).
- `whitespace_swap`: spaces → tab/newline/etc.
- `comment_split_keywords`: `SELECT` → `SE/**/LECT`.
- `versioned_comment`: `SELECT` → `/*!50000SELECT*/` (MySQL executes inside `/*! */`).

**XSS.**
- `slash_instead_of_space`: `<svg onload=` → `<svg/onload=`.
- `tag_case_break`, `insert_null_byte`, `event_handler_swap`, `split_script_tag`.

**Why a flat, ordered, tagged list?** The registry stores each mutation as a `Mutation(name,
category, fn, preserves)`. The ordered list *is* `Discrete(19)`. Keeping it flat and named makes
the learned policy **inspectable** — we can count how often each action is chosen and explain the
strategy (see `results/action_usage.png`). `preserves` documents whether a mutation is provably
semantics-preserving; the **oracle** (Section 7) is the real guarantee.

---

## 5. The observation (featurization)

**Code:** `_featurize(...)` in `waf_rl/env.py`. Produces $\phi(s) \in \mathbb{R}^{48}$.

We use **hand-crafted, interpretable features** rather than learned token embeddings. Reasons:
(1) they're enough signal for the agent to reason about quotes/comments/encoding/WAF-state; (2)
they're cheap and stable; (3) they're explainable in an interview. The 48 dims are:

- **23 content features** (each normalized to roughly $[0,1]$): payload length $\min(\text{len}/200,1)$;
  counts of `'` `"` spaces `/*` `--/#` `<` `>` `=` `(` `%` `&` and non-space whitespace, each
  divided by a cap then clipped; and binary flags for `union`, `select`, `||`, `&&`, `script`,
  `javascript:`, `0x`, `/*!`, and any `on…=` event handler.
- **4 WAF-state features**: $\min(\text{score}/30, 1)$; a blocked flag; $\min(|\text{matched rules}|/10,1)$;
  and the signed improvement $\mathrm{clip}((\text{prev}-\text{new})/30, -1, 1)$.
- **3 episode features**: step fraction $t/T$, and two attack-type one-hots (sqli, xss).
- **18 last-action one-hot** dims (which mutation was applied last).

Normalization keeps inputs on a common scale so no single feature dominates the first layer of
the policy/value MLP — important because neural nets train poorly on wildly different magnitudes.
Including the **current score, blocked flag, and last action** is what makes the state Markovian
enough: the agent can "see where it stands" and avoid repeating a useless move.

The `observation_space` is `Box(low=-1, high=1, shape=(48,))` (the only dim that can go negative
is the signed improvement).

---

## 6. The reward function

**Code:** `step()` in `waf_rl/env.py`. Constants at the top of the file.

Let $\sigma_t$ be the anomaly score before step $t$ and $\sigma_{t+1}$ after. For a mutation that
keeps the attack valid (oracle passes):

$$ r_t = \underbrace{\beta\,(\sigma_t - \sigma_{t+1})}_{\text{dense shaping}} \; - \; \underbrace{\kappa}_{\text{step cost}} \; + \; \underbrace{B \cdot \mathbb{1}[\text{not blocked}]}_{\text{bypass bonus}} $$

with $\beta = 0.5$ (`SCORE_SCALE`), $\kappa = 0.2$ (`STEP_COST`), $B = 10$ (`BYPASS_BONUS`). If the
mutation **breaks** the attack (oracle fails), the payload is **reverted** and

$$ r_t = -\kappa - P_{\text{inv}}, \qquad P_{\text{inv}} = 5 \;(\texttt{INVALID\_PENALTY}). $$

**Term-by-term rationale.**
- **Dense shaping $\beta(\sigma_t-\sigma_{t+1})$**: rewards *progress* toward passing even while
  still blocked. This is the textbook fix for the **sparse-reward problem** — without it, reward
  is non-zero only on the rare full bypass and the agent can't learn. $\beta=0.5$ balances shaping
  against the bonus (a 10-point score drop = +5, comparable to but below $B=10$, so a real bypass
  is always worth more than mere score reduction).
- **Bypass bonus $B$**: the actual objective. Large and terminal.
- **Step cost $\kappa$**: a small negative each step pressures the agent toward *short* evasion
  chains (efficiency), which is also a metric we report (avg steps to bypass).
- **Invalidity penalty + revert**: the **anti-cheating** mechanism. Because a broken payload is
  reverted (never persists), the agent can *never* reach a terminal "passed-but-not-an-attack"
  state. This is stronger than only penalizing: it removes the cheat from the reachable state
  space entirely. (For the live-app env we use a variant — Section 13 — because there the real app
  is the oracle and there's no anomaly score.)

This is a form of **potential-based reward shaping**: using $\Phi(s) = -\sigma(s)$ as a potential,
$\beta(\sigma_t - \sigma_{t+1}) = \beta(\Phi(s_{t+1}) - \Phi(s_t))$, which (in the ideal case) does
not change the optimal policy, only speeds learning.

---

## 7. The functionality oracle

**Code:** `waf_rl/oracle.py`.

The oracle answers: *is this mutated payload still a real attack?* The key idea:

> The **WAF** parses **shallowly** (it might only lowercase). The **app/database** parses
> **thoroughly** (URL-decode, HTML-decode, strip comments, ignore null bytes). A bypass lives in
> the **gap** between the two: a payload the WAF waves through but the app still executes.

So the oracle models the *app's* thorough normalization $\mu(\cdot)$, then checks an attack
signature survives. $\mu$ (function `_app_normalize`):
1. URL-decode up to 3× (undo single/double encoding),
2. HTML-entity decode (`&#60;`→`<`),
3. drop null/format bytes,
4. strip inline SQL comments (`/*…*/`),
5. collapse whitespace, lowercase.

Then:
- **SQLi valid** iff $\mu(x)$ matches any signature in a list: a numeric comparison/tautology
  (allowing hex / `(SELECT n)` operands), a string comparison `'a'='a'`, `UNION…SELECT`,
  `SELECT…FROM`, a time-based call, or `'<quote> OR/AND/||/&&`.
- **XSS valid** iff $\mu(x)$ contains `<script`, `javascript:`, or an injected tag carrying a
  sink (`on…=` / `alert(`).

**Why this design is correct and necessary.** If the oracle normalized *exactly like the WAF*,
then "oracle says attack" ⟺ "WAF blocks" and **no bypass could exist** — the agent could never
win. By making the oracle strictly *more* thorough than the WAF, we (a) make bypasses possible and
(b) reject "dead" payloads (e.g. `xqzplmokn` that passes the WAF but isn't an attack). It's a
heuristic — the rigorous version is *executing* the payload, which is exactly what the real-app
validation does (Section 12).

---

## 8. PPO, the learning algorithm, in depth

We use **Proximal Policy Optimization** (`stable_baselines3.PPO`), the field standard for this
task. PPO is an **actor–critic, policy-gradient** method. Two networks (here MLPs sharing input):
the **actor** $\pi_\theta(a\mid s)$ and the **critic** $V_\phi(s)$ estimating the value of a state.

**Policy gradient.** The gradient of $J(\theta)$ is
$\nabla_\theta J = \mathbb{E}[\nabla_\theta \log \pi_\theta(a_t\mid s_t)\, A_t]$, where $A_t$ is the
**advantage** — how much better action $a_t$ was than the critic expected. Pushing up
$\log\pi$ for high-advantage actions makes good actions more likely.

**Advantage via GAE.** We estimate $A_t$ with **Generalized Advantage Estimation**. With TD-error
$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$,

$$ \hat{A}_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l \, \delta_{t+l}, \qquad \lambda = 0.95 . $$

$\lambda$ trades bias vs. variance: $\lambda{\to}0$ uses the one-step TD (low variance, biased),
$\lambda{\to}1$ uses full Monte-Carlo returns (unbiased, high variance). $0.95$ is the usual sweet
spot.

**The clipped surrogate objective.** Let $\rho_t(\theta) = \dfrac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}$
be the probability ratio between the updated and the data-collecting policy. PPO maximizes

$$ L^{\text{CLIP}}(\theta) = \mathbb{E}_t\Big[ \min\big( \rho_t \hat{A}_t,\; \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat{A}_t \big) \Big], \quad \epsilon = 0.2 . $$

The **clip** prevents the update from moving the policy too far in one step (if $\rho_t$ strays
outside $[1-\epsilon, 1+\epsilon]$ the objective flattens, removing the incentive to push further).
This is what makes PPO **stable** — it's the "proximal" in the name, a cheap stand-in for a trust
region.

**Full loss.** PPO minimizes
$$ L = -L^{\text{CLIP}} + c_1\, \underbrace{\mathbb{E}[(V_\phi(s_t) - \hat{R}_t)^2]}_{\text{value loss}} - c_2\, \underbrace{\mathbb{E}[\mathcal{H}(\pi_\theta(\cdot\mid s_t))]}_{\text{entropy bonus}} , $$
with $\hat{R}_t = \hat{A}_t + V(s_t)$ the value target. The **value loss** trains the critic; the
**entropy bonus** $\mathcal{H}$ (weight $c_2 = $ `ent_coef`) keeps the policy stochastic so it keeps
**exploring** instead of collapsing onto one action prematurely — which matters a lot here
(Section 13 shows what happens when exploration/reward is mis-set).

**Why PPO over DQN here?** DQN learns action *values* and is great for discrete actions, but PPO's
on-policy clipped updates are more robust to our shaped, sometimes-noisy reward and to
domain-randomized, non-stationary episodes (different sites each episode). The literature for RL
WAF evasion (Wang et al.) also uses PPO.

---

## 9. Training setup & hyperparameters

**Code:** `train.py` (per-PL), `train_fleet.py` (generalist), `train_real.py` (live stack).

- **Vectorized envs**: `DummyVecEnv` with `n_envs=8` runs 8 environment copies so each PPO
  rollout gathers diverse experience. (`train_real.py` uses `SubprocVecEnv` to parallelize the
  *HTTP* round-trips to the live WAF.)
- **Rollout / update**: `n_steps=512` per env → 4096 transitions per update; `n_epochs=10`
  passes over each batch; `batch_size=128` minibatches.
- **Optimizer**: Adam, `learning_rate=3e-4` (PPO's standard).
- $\gamma=0.99$, $\lambda=0.95$ (GAE), $\epsilon=0.2$ (clip), `ent_coef=0.01` (0.03 for the harder
  live-stack task to encourage exploration).
- **Domain randomization** (generalist): each `reset()` samples a site from `waf_pool` (the env's
  `waf_pool` support). This forces a policy that works across firewall policies, not one site.
- **Per-PL budget** 150k steps; **generalist** 400k; **live stack** 50k (HTTP-bound).

A small **callback** periodically evaluates greedy bypass rate and logs a learning curve
(`runs/curve_*.csv`) used by the plots.

---

## 10. Evaluation methodology & metrics

**Code:** `waf_rl/evaluation.py`, `evaluate.py`, `benchmark.py`.

For each seed we run `attempts_per_seed` independent episodes with the **greedy** (deterministic)
policy, each with a different RNG seed so mutation randomness and trajectories vary. Metrics:
- **Bypass rate** = fraction of attempts that reach a valid bypass (the headline).
- **Per-attack-type rate** (SQLi vs XSS) — reveals where the agent is strong/weak.
- **Avg steps to bypass** — efficiency; lower is better.
- **Action usage histogram** — which mutations the policy favors (interpretability).
- **Example bypasses** — deduped real payloads it discovered.

We always compare against a **random-action baseline** on the identical WAF — without it, an
absolute bypass rate is meaningless. We also evaluate on **held-out sites** never seen in training
to separate generalization from memorization.

---

## 11. The simulated fleet & generalization

**Code:** `waf_rl/targets.py`, `train_fleet.py`, `benchmark.py`.

The fleet is 12 "sites", each a `MockWAF` with a different `(paranoia, threshold, url_decode)`
policy (e.g. `fintech-bank` = PL3/thr4/decode; `legacy-forum` = PL2/thr5/no-decode). 9 are used
for training, **3 are held out**. We train one **generalist** with domain randomization and
benchmark across the whole fleet.

**Result:** mean bypass **91% on training sites, 60% on unseen sites** (random baseline ~48%
overall). The seen/unseen gap is the honest cost of generalization; 60% on *never-seen* firewall
configs shows the policy learned transferable evasion structure, not site-specific tricks. See
`results/fleet_heatmap.png` and `results/fleet_learning_curve.png`.

---

## 12. Real apps & true exploitation

**Code:** `webapps/vulnshop/app.py`, `docker/docker-compose.apps.yml`, `waf_rl/real_targets.py`,
`waf_rl/real_env.py`, `train_real.py`, `scripts/validate_real_apps.py`.

VulnShop is an intentionally-vulnerable Flask app with **real** sinks backed by SQLite:
`/login` (auth-bypass via raw SQL), `/product` (UNION exfil), `/search` (reflected XSS). We put
**real ModSecurity + OWASP CRS** in front of it. Now "success" is the strongest possible oracle:
the request must (1) not be 403'd by CRS **and** (2) actually exploit the app (the FLAG returns, or
a live XSS reflects). The agent is trained *directly against this live stack* (`RealAppEnv`).

We report three numbers per endpoint (`results/real_app_bars.png`):
1. **App vulnerable** (raw attack vs the app with no WAF) — proves the sink is real (100%).
2. **CRS blocks raw** — how many textbook attacks CRS stops.
3. **Agent true-exploit through CRS** — evades CRS *and* exploits.

**Result:** on `/login`, the agent reaches **80% true exploitation** through real CRS (comment-style
auth bypass, e.g. `admin'-- `), while `/product` (UNION) and `/search` (XSS) stay **0%** — CRS's
SQLi/XSS keyword rules are strong, but its out-of-the-box coverage of comment-style auth bypass is
weak. That contrast is a genuine security finding.

---

## 13. Two deep lessons

**(a) WAF-bypass ≠ exploitation.** Many payloads that fool a WAF are *functionally dead*. An
entity-encoded `&#39;` sails past CRS but reaches the database as the literal text `&#39;`, not a
quote — so it never injects. A URL-encoded `%3Cscript%3E` passes the WAF but the app reflects it as
visible text, not a live tag. The heuristic oracle approximates this; the **real app proves it**.
This is why our generalist (trained with the heuristic oracle, which is lenient about encoding)
scored **0%** real exploitation at first — it over-relied on encoding.

**(b) Reward hacking.** Our first live-stack reward made "passed the WAF but didn't exploit"
($-0.15$) *cheaper* than "blocked" ($-0.3$). The agent promptly learned to **URL-encode everything**:
it sailed past the WAF (avoiding the $-0.3$) without ever exploiting — a textbook reward hack that
exploited a loophole in the reward rather than solving the task. The fix was to make both
non-exploit outcomes cost the **same** ($-0.3$), so the *only* way to improve is genuine
exploitation. After the fix, true exploitation went from 0% → 80% on `/login`. (See the commit
history and `waf_rl/real_env.py`.)

---

## 14. Extended analyses

**Code:** `train_dqn.py` + `compare_algos.py`; `waf_rl/rule_synth.py` + `defend.py`;
`train_fleet.py --extended` + `compare_actionspace.py`.

### (a) The defensive loop — turning the attacker into a hardener

The whole point is defense, so we close the loop. `waf_rl/rule_synth.py` takes the payloads the
agent discovered and **auto-generates new detection rules**. The method is a deliberately simple,
explainable **greedy set-cover**: from a library of candidate evasion-signature regexes (inline
comments, alt operators, hex, entities, `%XX`, …), each candidate is scored by *coverage* (how many
discovered bypasses it matches, on MockWAF-normalized text) and *benign hits* (false positives on a
known-good corpus). Drop anything with a benign hit; greedily take the highest-coverage candidate
until all bypasses are covered. Each survivor becomes a `Rule(score=5, paranoia=1)`.

Result (`defend.py`): **2 synthesized rules re-block 100%** of the agent's PL1 bypasses with **0%
false positives**, dropping the static agent from **100% → 0%**. Caveat: this defeats a *fixed*
policy; a *retrained* agent would start a new arms-race round (future work).

### (b) Algorithm ablation — PPO vs DQN

`train_dqn.py` trains **DQN** (a value-based, off-policy method: it learns $Q(s,a)$ and acts
greedily w.r.t. it, with an experience-replay buffer and a target network) on the identical env, for
a fair comparison. Result (`compare_algos.py`): both reach **100%** at PL1/PL2; at the hardest
**PL3, PPO 70% vs DQN 67%** (random 17%). Takeaway: the task is well-posed enough that two very
different RL algorithms both solve the easy/medium cases; PPO's on-policy clipped updates give a
small edge on the hard, noisier case.

### (c) Action-space ablation — do broader mutations help?

We extend the action space from 19 → 23 moves (unicode escape `\uXXXX`, scientific notation `1e0`,
keyword-wide comment splitting, uncommon XSS tag/handler vectors), retrain a generalist
(`train_fleet.py --extended`), and benchmark vs the base generalist (`compare_actionspace.py`). The
env is parameterized by its mutation set (`WafEvasionEnv(mutations=...)`), with the observation's
last-action one-hot sized to `len(mutations)` — so the default (19) keeps all existing 48-dim models
valid, while the extended set yields a 52-dim space.

Result: mean fleet bypass **83% → 100%** (unseen sites **60% → 100%**). The agent achieves this
**entirely via the new `\uXXXX` unicode-escape** (used 100% of the time), which the MockWAF doesn't
canonicalize. Two honest readings: (i) a richer action space genuinely finds evasions a smaller one
cannot; (ii) like other encoding bypasses, this is a *WAF-bypass*, not necessarily a functional
*exploit* (§13a) — and the defensive loop would patch exactly this gap with one `\\u` rule. It is a
crisp, end-to-end illustration of why a WAF must canonicalize **every** encoding before matching.

## 15. Limitations & future work

- **Heuristic oracle** for fast training is an approximation; the real-app path shows its gap.
  Future: execute SQLi against a real DB / render XSS in a headless browser as the training oracle.
- **Mutations can't delete tokens**, so the agent can't turn an `OR`-keyword attack into a
  comment-only bypass; it can only transform what's there. A richer action space (insert/delete
  AST nodes) would broaden discovery.
- **MockWAF is a simplification** of CRS — transfer drops from 67% (PL1) to 0% (PL3). Training
  directly against real CRS (slow, HTTP-bound) would close this.
- **Defensive loop (GenXSS-style)**: implemented (§14a). Next: a multi-round arms race that
  *retrains* the agent against the hardened WAF to see whether evasion recovers.
- **Algorithm ablation**: PPO vs DQN done (§14b). Next: A2C, and learned token embeddings vs
  hand-crafted features.

---

## 16. Glossary

- **WAF** — Web Application Firewall.
- **CRS** — OWASP Core Rule Set, the rule pack ModSecurity runs.
- **Anomaly score** — sum of matched-rule severities; block if ≥ threshold.
- **Paranoia level** — CRS strictness tier (1–4).
- **SQLi / XSS** — SQL injection / cross-site scripting.
- **MDP** — Markov Decision Process: states, actions, transitions, rewards, discount.
- **Policy $\pi_\theta$** — the learned map from state to action distribution.
- **Advantage $A_t$** — how much better an action was than the critic's expectation.
- **GAE** — Generalized Advantage Estimation (bias/variance-traded advantage).
- **PPO** — Proximal Policy Optimization (clipped policy-gradient algorithm).
- **Domain randomization** — randomizing the environment (here, the site) each episode to force
  generalization.
- **Reward hacking** — the agent maximizing reward via a loophole instead of solving the task.
- **Oracle** — the check that a mutated payload is still a working attack.
