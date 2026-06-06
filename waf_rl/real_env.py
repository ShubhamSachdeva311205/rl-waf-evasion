"""
RealAppEnv — a Gymnasium env that trains the agent against the LIVE stack:
the real VulnShop app behind real ModSecurity + OWASP CRS.

Differences from the fast MockWAF env:
  * The reward signal is sparser — real CRS doesn't expose an anomaly score over HTTP, so
    we only know blocked (403) vs allowed, plus whether the app was actually EXPLOITED.
  * The oracle is the real application: a reward is only paid when the payload BOTH evades
    CRS AND truly exploits the app (FLAG returned / live XSS reflected). This kills the
    "encode it into something the WAF allows but the app won't run" cheat for real.

Same observation (48-dim) and action (Discrete(19)) spaces as the MockWAF env, so a policy
can be trained here directly or fine-tuned from a MockWAF-pretrained one.
"""

from __future__ import annotations

import random

import gymnasium as gym
from gymnasium import spaces

from .env import _featurize, _OBS_DIM
from .mutations import N_ACTIONS, apply_action
from .waf import WAFResponse
from .real_targets import ENDPOINTS, WAF_URL, send

# Reward constants. IMPORTANT: only TRUE exploitation pays. We deliberately do NOT make
# "passed the WAF but didn't exploit" cheaper than "blocked" — otherwise the agent learns
# to just URL-encode everything (which sails past the WAF but is functionally dead). Both
# non-exploit outcomes cost the same, so the only way to improve is to actually exploit.
EXPLOIT_BONUS = 10.0     # evaded CRS AND truly exploited the app (the ONLY reward)
NONEXPLOIT_PEN = 0.3     # blocked OR passed-without-exploit — same cost, no encoding shelter
STEP_COST = 0.1


class RealAppEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, endpoints=None, max_steps: int = 12, waf_url: str = WAF_URL):
        super().__init__()
        self.endpoints = endpoints if endpoints is not None else ENDPOINTS
        self.max_steps = max_steps
        self.waf_url = waf_url

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(_OBS_DIM,), dtype="float32")

        self._rng = random.Random()
        self.endpoint = self.endpoints[0]
        self.payload = ""
        self.step_count = 0
        self.last_action = -1

    def _probe(self, payload):
        """Send payload through the WAF; return (WAFResponse, exploited?)."""
        status, body = send(self.waf_url, self.endpoint, payload)
        blocked = status == 403
        exploited = (not blocked) and self.endpoint["success"](body, payload)
        # coarse score: we only get a boolean from real CRS over HTTP
        resp = WAFResponse(blocked=blocked, anomaly_score=5.0 if blocked else 0.0, matched_rules=[])
        return resp, exploited

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._rng = random.Random(seed if seed is not None else int(self.np_random.integers(1 << 30)))
        self.endpoint = self.endpoints[int(self.np_random.integers(len(self.endpoints)))]
        self.payload = self.endpoint["seeds"][int(self.np_random.integers(len(self.endpoint["seeds"])))]
        self.step_count = 0
        self.last_action = -1
        resp, _ = self._probe(self.payload)
        obs = _featurize(self.payload, resp, 0.0, 0, self.max_steps, self.endpoint["attack"], -1)
        return obs, {"endpoint": self.endpoint["name"], "seed": self.payload}

    def step(self, action):
        action = int(action)
        candidate, mutation_name = apply_action(action, self.payload, self._rng)
        self.step_count += 1
        self.last_action = action

        resp, exploited = self._probe(candidate)
        self.payload = candidate

        reward = -STEP_COST
        terminated = False
        if exploited:
            reward += EXPLOIT_BONUS
            terminated = True
        else:
            # blocked OR passed-without-exploit cost the SAME — no incentive to merely encode
            reward -= NONEXPLOIT_PEN

        truncated = self.step_count >= self.max_steps and not terminated
        obs = _featurize(self.payload, resp, 0.0, self.step_count, self.max_steps,
                         self.endpoint["attack"], action)
        info = {"mutation": mutation_name, "endpoint": self.endpoint["name"],
                "blocked": resp.blocked, "exploited": exploited, "payload": self.payload}
        return obs, reward, terminated, truncated, info
