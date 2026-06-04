# Research Notes — RL for WAF Evasion

A short literature + code review done before building the RL environment, to ground
our design in what actually works. Everything here is defensive research: discovering
bypasses to find and patch a firewall's blind spots, run locally against our own WAF.

## Primary references reviewed

| # | Source | Type | What we took from it |
|---|--------|------|----------------------|
| 1 | **WAF-A-MoLE** — Demetrio, Valenza, Costa, Lagorio ([arXiv:2001.01952](https://arxiv.org/abs/2001.01952), [code](https://github.com/AvalZ/WAF-A-MoLE)) | Tool + paper (2020) | The canonical **semantics-preserving SQLi mutation operators**; how to keep a payload valid *by construction*. Read its source directly. |
| 2 | **Evading WAFs with Reinforcement Learning** — Xianbo Wang et al. ([OpenReview](https://openreview.net/forum?id=m5AntlhJ7Z5)) | Paper | Uses **PPO** on an **OpenAI-Gym** WAF-evasion env; black-box ModSecurity + grey-box WAF-Brain. Confirms our exact architecture. |
| 3 | **GenXSS** ([arXiv:2504.08176](https://arxiv.org/abs/2504.08176), 2025) | Paper | Generates XSS payloads (80% bypass ModSecurity+CRS), then **auto-generates 15 CRS rules that re-block 86%** — the full "evade → patch" loop. Great resume framing. |
| 4 | **sqlmap tamper scripts** ([code](https://github.com/sqlmapproject/sqlmap)) | Tool | A ~60-entry **taxonomy of real bypass transforms** — our action-space checklist. |

## Lesson 1 — How to NOT cheat (the functionality oracle), solved two ways

The "cheating problem" we flagged (agent mutates an attack into harmless gibberish
that passes the WAF) is the central correctness issue. The literature solves it two ways:

- **(A) Semantics-preservation BY CONSTRUCTION — WAF-A-MoLE's approach.** Every mutation
  operator is an *equivalence rewrite*: it only swaps things that are provably equivalent
  in SQL. It tokenizes with `sqlparse` and swaps **only real SQL tokens** — e.g. `OR`↔`||`,
  `=`↔`LIKE`, space↔`/**/`, `1`↔`0x1`, append `AND True`/`OR False`. Because the rewrite is
  equivalence-preserving, the result is *guaranteed* to still be the same attack. **No
  post-hoc check needed.** This is cleaner and faster than checking after the fact.
- **(B) Execution / parse oracle — verify after mutating.** Run the mutated payload against
  a real DB (or parse it) and confirm it still triggers the intended effect. Heavier but
  catches operators that *can* break semantics.

**Our decision:** adopt a **hybrid**. Make the mutation set predominantly type-(A)
equivalence-preserving (so we get correctness for free), and add a lightweight type-(B)
oracle (parse-check + a "core attack tokens survived" check) as a safety net + a reward gate.

## Lesson 2 — WAF-A-MoLE is NOT reinforcement learning (this is our contribution)

WAF-A-MoLE picks its next mutation **at random** (guided hill-climbing / genetic search on
the WAF score). That's the gap our project fills:

> We keep WAF-A-MoLE's proven semantics-preserving operators, but replace *random* mutation
> selection with a **learned PPO policy** that, given the current payload's state, picks the
> mutation most likely to lower the score. "Learned policy vs. random search" is the crisp
> one-sentence thesis of the project.

WAF-A-MoLE's 9 SQLi strategies (from `payloadfuzzer/sqlfuzzer.py`):
`spaces_to_comments`, `random_case`, `swap_keywords`, `swap_int_repr`,
`spaces_to_whitespaces_alternatives`, `comment_rewriting`, `change_tautologies`,
`logical_invariant`, `reset_inline_comments`.

## Lesson 3 — Reward design: dense reward from the anomaly score

Consensus fix for the **sparse-reward** problem (only rewarding a full bypass is too rare to
learn from): build a **dense** reward from the WAF's anomaly score so every step that lowers
the score is encouraged. Our planned reward matches the literature:

```
reward =  w1 * (prev_score - new_score)     # dense shaping: reward score drops
        + BYPASS_BONUS   if not blocked AND still-valid-attack (oracle passes)
        - INVALID_PEN    if oracle says the attack was destroyed
        - STEP_COST                          # efficiency: fewer mutations is better
```

## Lesson 4 — Real CRS scoring (validated our MockWAF!)

Reading WAF-A-MoLE's `models/modsec_wrapper.py` confirmed how real ModSecurity+CRS scores,
and our MockWAF already matches it:

- Each matched rule contributes its **severity score**: `CRITICAL=5, ERROR=4, WARNING=3,
  NOTICE=2`. (Our mock's 5/4/3/2 scores are exactly this.)
- Total = **sum of severities**, filtered by **paranoia level** (1–4); blocked if total ≥ 5.
- **Action item:** add a `paranoia_level` knob to MockWAF to mirror CRS (higher PL = more
  rules active = harder). Lets us report "evasion rate vs. paranoia level," a strong metric.

## Lesson 5 — Algorithm & observation

- **Algorithm:** **PPO** is the field's default for this task (Wang et al., and the grey-box
  XSS fuzzing paper). We'll use `stable_baselines3.PPO`; optionally compare against DQN as a
  resume "ablation."
- **Observation:** start with an **interpretable hand-crafted feature vector** (length, counts
  of quotes/comments/keywords/encoded chars, last action, step index, last WAF score). Easy to
  explain; can upgrade to token embeddings later.

## Action items for our build (deltas to the original plan)

1. **Expand the SQLi action space** with the proven equivalence-preserving operators we're
   missing: `logical_invariant` (append `AND True`/`OR False`), `change_tautologies`,
   `swap_int_repr` (`1`→`0x1`→`(SELECT 1)`).
2. **Make keyword/case swaps token-aware** (use `sqlparse`) so they only touch real SQL tokens
   — this is what makes them semantics-preserving.
3. **Add a functionality oracle** module (parse-check + core-token-survival) as a reward gate.
4. **Add `paranoia_level` to MockWAF** to mirror real CRS difficulty.
5. **Stretch / resume gold:** after training, take the discovered bypasses and (à la GenXSS)
   propose new detection rules that re-block them — demonstrating the full defensive loop.

## Sources
- WAF-A-MoLE: https://arxiv.org/abs/2001.01952 · https://github.com/AvalZ/WAF-A-MoLE
- Evading WAFs with RL (Wang et al.): https://openreview.net/forum?id=m5AntlhJ7Z5
- GenXSS (2025): https://arxiv.org/abs/2504.08176
- sqlmap: https://github.com/sqlmapproject/sqlmap
- OWASP CRS: https://coreruleset.org/
