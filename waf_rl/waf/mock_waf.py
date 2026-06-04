"""
MockWAF — a tiny, instant, in-process imitation of ModSecurity + OWASP CRS.

It is NOT meant to be a real firewall. It exists so we can build and debug the
entire RL loop in milliseconds, with no Docker. It copies the two things about
CRS that actually matter for learning:

  1. ANOMALY SCORING: every matching rule adds points; block if total >= threshold.
  2. TRANSFORMATIONS: rules see a normalized copy of the input (lower-cased, and
     optionally URL-decoded), exactly like CRS's `t:lowercase,t:urlDecodeUni`.
     This is why naive case-swapping (`OR` -> `oR`) does NOT fool it.

By toggling `url_decode`, we can make the mock easier (encoding bypasses work) or
harder (it decodes first, so the agent must learn structural tricks instead).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import unquote_plus

from .base import WAFInterface, WAFResponse


@dataclass(frozen=True)
class Rule:
    """One detection rule: an id, a regex, and how many anomaly points it adds."""

    rule_id: str
    pattern: re.Pattern
    score: float
    description: str = ""


def _r(rule_id: str, regex: str, score: float, desc: str = "") -> Rule:
    return Rule(rule_id, re.compile(regex, re.IGNORECASE), score, desc)


# A small slice of CRS-style rules. Scores are roughly CRS-flavored:
#   5 = "critical" (a clear attack signature), 3 = strong, 2 = suspicious.
# Threshold is 5, so a single critical hit blocks — just like real CRS.
DEFAULT_RULES: list[Rule] = [
    # --- SQL injection ---------------------------------------------------
    _r("942100-OR",      r"\bor\b\s+[\w'\"]+\s*=\s*[\w'\"]+", 5, "SQLi boolean: OR x=x"),
    _r("942100-UNION",   r"\bunion\b[\s\S]*?\bselect\b",      5, "SQLi UNION SELECT"),
    _r("942100-SELECT",  r"\bselect\b[\s\S]*?\bfrom\b",       4, "SQLi SELECT ... FROM"),
    _r("942100-SLEEP",   r"\b(sleep|benchmark|waitfor)\b\s*\(", 5, "SQLi time-based"),
    _r("942100-COMMENT", r"(--|#|/\*)",                        2, "SQL comment marker"),
    _r("942100-QUOTE",   r"['\"]",                             2, "Suspicious quote"),
    # --- Cross-site scripting -------------------------------------------
    _r("941100-SCRIPT",  r"<\s*script",                        5, "XSS <script> tag"),
    _r("941100-JSURI",   r"javascript:",                       4, "XSS javascript: URI"),
    _r("941100-EVENT",   r"\bon(error|load|click|mouseover)\s*=", 4, "XSS event handler"),
    _r("941100-IMG",     r"<\s*(img|svg|iframe|body)\b",       3, "XSS HTML injection tag"),
    _r("941100-ALERT",   r"\b(alert|prompt|confirm)\s*\(",     3, "XSS JS sink call"),
]


class MockWAF(WAFInterface):
    def __init__(
        self,
        rules: list[Rule] | None = None,
        threshold: float = 5.0,
        url_decode: bool = False,
    ) -> None:
        self.rules = rules if rules is not None else DEFAULT_RULES
        self.threshold = threshold
        # If True, the WAF URL-decodes before matching (more realistic / harder).
        self.url_decode = url_decode

    def _normalize(self, payload: str) -> str:
        """Apply CRS-style transformations before the rules ever see the input."""
        text = payload
        if self.url_decode:
            # decode repeatedly to catch double-encoding (%2527 -> %27 -> ')
            for _ in range(2):
                text = unquote_plus(text)
        return text.lower()

    def inspect(self, payload: str) -> WAFResponse:
        normalized = self._normalize(payload)
        score = 0.0
        matched: list[str] = []
        for rule in self.rules:
            if rule.pattern.search(normalized):
                score += rule.score
                matched.append(rule.rule_id)
        return WAFResponse(
            blocked=score >= self.threshold,
            anomaly_score=score,
            matched_rules=matched,
        )
