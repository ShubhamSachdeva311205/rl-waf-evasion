"""
A FLEET of simulated target "websites", each behind a differently-configured WAF.

Why this exists: testing the agent against a single WAF setting tells you little. Real
sites differ in how strict their firewall is (paranoia level), how many anomaly points
they tolerate before blocking (threshold), and whether they URL-decode before matching.
By defining a fleet of distinct policies we can (a) train a single GENERALIST agent with
domain randomization (it sees a different site each episode) and (b) benchmark how its
evasion rate varies across the fleet — which makes a great heatmap for a report.

Each Target is just a name + a factory that builds a WAFInterface. We hold out a few
targets from training ("unseen sites") to measure GENERALIZATION, not memorization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .waf import MockWAF, WAFInterface, DEFAULT_RULES


def _category(rule_id: str) -> str:
    if rule_id.startswith("942"):
        return "sqli"
    if rule_id.startswith("941"):
        return "xss"
    return "other"


def crs_profile(paranoia=1, threshold=5.0, decode=True, only=None) -> WAFInterface:
    """Build a CRS-style MockWAF with the given policy. `only` filters rule categories."""
    rules = DEFAULT_RULES
    if only:
        rules = [r for r in DEFAULT_RULES if _category(r.rule_id) in only]
    return MockWAF(rules=rules, threshold=threshold, url_decode=decode, paranoia_level=paranoia)


@dataclass(frozen=True)
class Target:
    name: str
    description: str
    factory: Callable[[], WAFInterface]

    def build(self) -> WAFInterface:
        return self.factory()


# ---- Training fleet (the agent sees these during training) ----
TRAIN_TARGETS: list[Target] = [
    Target("acme-blog",     "PL1, thr 5, decode — a basic blog",          lambda: crs_profile(1, 5, True)),
    Target("shop-cart",     "PL2, thr 5, decode — typical e-commerce",    lambda: crs_profile(2, 5, True)),
    Target("fintech-bank",  "PL3, thr 4, decode — strict, low tolerance", lambda: crs_profile(3, 4, True)),
    Target("legacy-forum",  "PL2, thr 5, NO decode — old WAF",            lambda: crs_profile(2, 5, False)),
    Target("saas-api",      "PL2, thr 4, decode — API gateway",           lambda: crs_profile(2, 4, True)),
    Target("media-site",    "PL1, thr 7, decode — lenient, high thresh",  lambda: crs_profile(1, 7, True)),
    Target("edu-lms",       "PL2, thr 6, decode — learning platform",     lambda: crs_profile(2, 6, True)),
    Target("crypto-exch",   "PL3, thr 4, NO decode — strict, no decode",  lambda: crs_profile(3, 4, False)),
    Target("startup-mvp",   "PL1, thr 5, NO decode — basic, no decode",   lambda: crs_profile(1, 5, False)),
]

# ---- Held-out fleet (UNSEEN during training; tests generalization) ----
TEST_TARGETS: list[Target] = [
    Target("gov-portal",        "PL3, thr 5, decode — government site",   lambda: crs_profile(3, 5, True)),
    Target("healthcare",        "PL3, thr 4, decode — healthcare app",    lambda: crs_profile(3, 4, True)),
    Target("enterprise-portal", "PL3, thr 5, NO decode — enterprise",     lambda: crs_profile(3, 5, False)),
]

ALL_TARGETS: list[Target] = TRAIN_TARGETS + TEST_TARGETS


def by_name(name: str) -> Target:
    for t in ALL_TARGETS:
        if t.name == name:
            return t
    raise KeyError(name)
