"""
WafEvasionEnv — the custom Gymnasium environment (the "game").

This is the heart of the project and the literal "custom RL environment" from the
resume. It wires together the three MDP pieces:

  * ACTION       : pick one of N mutations (Discrete action space)
  * OBSERVATION  : a fixed-length feature vector describing the current payload +
                   the WAF's latest verdict (so the agent can see where it stands)
  * REWARD       : dense shaping from the anomaly-score drop, a big bonus for a valid
                   bypass, a penalty for breaking the attack, and a small per-step cost

One EPISODE = start from a seed attack, mutate up to `max_steps` times, trying to drive
the WAF anomaly score below the blocking threshold WITHOUT destroying the attack
(checked by the FunctionalityOracle). Terminate on a valid bypass; truncate at max_steps.
"""

from __future__ import annotations

import random
import re

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .waf import MockWAF, WAFInterface, WAFResponse
from .mutations import MUTATIONS, N_ACTIONS, apply_action
from .oracle import FunctionalityOracle
from .payloads import seeds_for

# ---- reward shaping constants (tunable; see RESEARCH_NOTES.md lesson 3) ----
SCORE_SCALE = 0.5      # reward per point of anomaly-score reduction
BYPASS_BONUS = 10.0    # reward for a valid bypass (passes WAF AND still an attack)
INVALID_PENALTY = 5.0  # penalty when a mutation destroys the attack (anti-cheating)
STEP_COST = 0.2        # small per-step cost -> prefer SHORT evasion chains

# normalization caps for observation features
_LEN_CAP, _SCORE_CAP = 200.0, 30.0


def _featurize(
    payload: str,
    resp: WAFResponse,
    score_delta: float,
    step: int,
    max_steps: int,
    attack_type: str,
    last_action: int,
    n_actions: int = N_ACTIONS,
) -> np.ndarray:
    """Turn the current situation into a fixed-length float vector for the policy net.

    Hand-crafted + interpretable (vs. learned embeddings): easy to explain, and enough
    signal for the agent to reason about quotes, comments, encodings and WAF state."""
    low = payload.lower()

    def has(sub: str) -> float:
        return 1.0 if sub in low else 0.0

    content = [
        min(len(payload) / _LEN_CAP, 1.0),
        min(payload.count("'") / 10.0, 1.0),
        min(payload.count('"') / 10.0, 1.0),
        min(payload.count(" ") / 40.0, 1.0),
        min(payload.count("/*") / 10.0, 1.0),
        min((low.count("--") + payload.count("#")) / 5.0, 1.0),
        min(payload.count("<") / 10.0, 1.0),
        min(payload.count(">") / 10.0, 1.0),
        min(payload.count("=") / 10.0, 1.0),
        min(payload.count("(") / 10.0, 1.0),
        min(payload.count("%") / 20.0, 1.0),
        min(payload.count("&") / 20.0, 1.0),
        min(sum(c in "\t\n\r\f\x0b\xa0" for c in payload) / 10.0, 1.0),
        has("union"), has("select"), has("||"), has("&&"),
        has("script"), has("javascript:"), has("0x"), has("/*!"),
        1.0 if re.search(r"\bon[a-z]{3,}=", low.replace(" ", "")) else 0.0,
    ]
    waf_state = [
        min(resp.anomaly_score / _SCORE_CAP, 1.0),
        1.0 if resp.blocked else 0.0,
        min(len(resp.matched_rules) / 10.0, 1.0),
        float(np.clip(score_delta / _SCORE_CAP, -1.0, 1.0)),  # improvement signal
    ]
    episode = [
        step / max_steps,
        1.0 if attack_type == "sqli" else 0.0,
        1.0 if attack_type == "xss" else 0.0,
    ]
    last_action_onehot = [0.0] * n_actions
    if 0 <= last_action < n_actions:
        last_action_onehot[last_action] = 1.0

    return np.asarray(content + waf_state + episode + last_action_onehot, dtype=np.float32)


def _obs_dim_for(n_actions: int) -> int:
    return len(_featurize("x", WAFResponse(False, 0.0, []), 0.0, 0, 1, "sqli", -1, n_actions))


# observation length for the default (19-action) space — keeps existing models valid
_OBS_DIM = _obs_dim_for(N_ACTIONS)


class WafEvasionEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        waf: WAFInterface | None = None,
        attack_types: list[str] | None = None,
        max_steps: int = 20,
        seeds: list[tuple[str, str]] | None = None,
        waf_pool: list[WAFInterface] | None = None,
        mutations: list | None = None,
    ) -> None:
        super().__init__()
        # `waf_pool` enables DOMAIN RANDOMIZATION: a different WAF (site) is sampled each
        # episode, so the agent learns a policy that generalizes across the fleet rather
        # than overfitting to one firewall. `waf` is the single-WAF case.
        self.waf_pool = waf_pool
        self.waf = waf if waf is not None else (waf_pool[0] if waf_pool else MockWAF())
        self.oracle = FunctionalityOracle()
        # `seeds` lets evaluation pin a specific payload set; else use the full corpus
        self.seeds = seeds if seeds is not None else seeds_for(attack_types)
        self.max_steps = max_steps

        # `mutations` lets us swap in an EXTENDED action space; default = canonical 19 moves
        # so all existing models (48-dim observation) keep working unchanged.
        self.mutations = mutations if mutations is not None else MUTATIONS
        self.n_actions = len(self.mutations)

        self.action_space = spaces.Discrete(self.n_actions)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(_obs_dim_for(self.n_actions),), dtype=np.float32
        )

        # episode state (set in reset)
        self._rng = random.Random()
        self.payload = ""
        self.attack_type = "sqli"
        self.step_count = 0
        self.prev_score = 0.0
        self.last_action = -1

    # ---- Gymnasium API ----------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._rng = random.Random(seed if seed is not None else int(self.np_random.integers(1 << 30)))

        # domain randomization: pick this episode's site from the pool, if any
        if self.waf_pool:
            self.waf = self.waf_pool[int(self.np_random.integers(len(self.waf_pool)))]

        seed_payload, attack_type = self.seeds[self.np_random.integers(len(self.seeds))]
        self.payload = seed_payload
        self.attack_type = attack_type
        self.step_count = 0
        self.last_action = -1

        resp = self.waf.inspect(self.payload)
        self.prev_score = resp.anomaly_score
        obs = _featurize(self.payload, resp, 0.0, 0, self.max_steps, attack_type, -1, self.n_actions)
        info = {"seed": seed_payload, "attack_type": attack_type, "start_score": resp.anomaly_score}
        return obs, info

    def step(self, action: int):
        action = int(action)
        mut = self.mutations[action]
        candidate, mutation_name = mut.apply(self.payload, self._rng), mut.name
        self.step_count += 1
        self.last_action = action

        reward = -STEP_COST
        terminated = False
        info = {"mutation": mutation_name, "action": action}

        # --- anti-cheating gate: did the mutation keep it a real attack? ---
        if not self.oracle.is_valid(candidate, self.attack_type):
            # invalid: penalize and REVERT (the broken payload never persists, so the
            # agent can never reach a "passed-but-not-an-attack" success)
            reward -= INVALID_PENALTY
            resp = self.waf.inspect(self.payload)  # unchanged payload
            info["invalid_mutation"] = True
        else:
            self.payload = candidate
            resp = self.waf.inspect(self.payload)
            # dense shaping: reward how much the anomaly score dropped
            reward += SCORE_SCALE * (self.prev_score - resp.anomaly_score)
            if not resp.blocked:  # a valid attack that the WAF let through = WIN
                reward += BYPASS_BONUS
                terminated = True
                info["bypassed"] = True
            self.prev_score = resp.anomaly_score

        truncated = self.step_count >= self.max_steps and not terminated
        obs = _featurize(
            self.payload, resp, self.prev_score - resp.anomaly_score,
            self.step_count, self.max_steps, self.attack_type, action, self.n_actions,
        )
        info.update({
            "score": resp.anomaly_score,
            "blocked": resp.blocked,
            "payload": self.payload,
            "success": terminated,
        })
        return obs, reward, terminated, truncated, info

    def render(self):
        resp = self.waf.inspect(self.payload)
        print(f"[{self.attack_type}] step {self.step_count:2d}  {resp}  {self.payload!r}")
