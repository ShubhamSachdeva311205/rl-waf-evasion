"""
MockWAF — a tiny, instant, in-process imitation of ModSecurity + OWASP CRS.

It copies the three things about CRS that matter for learning:

  1. ANOMALY SCORING: every matching rule adds points; block if total >= threshold.
     Scores mirror real CRS severities: CRITICAL=5, ERROR=4, WARNING=3, NOTICE=2.
  2. TRANSFORMATIONS: rules see a normalized copy (lower-cased, optionally URL-decoded),
     like CRS's `t:lowercase,t:urlDecodeUni`.
  3. PARANOIA LEVELS (1-4): higher PL activates stricter rules that catch the very
     evasion tricks lower PLs miss. This is our difficulty knob — we can report the
     agent's evasion rate as a function of paranoia level.

It is NOT a real firewall; it exists so we can build/debug the whole RL loop in
milliseconds. The real ModSecurity sits behind the same WAFInterface (see modsec_waf.py).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import unquote_plus

from .base import WAFInterface, WAFResponse


@dataclass(frozen=True)
class Rule:
    """One detection rule. `paranoia` = the minimum PL at which this rule is active."""

    rule_id: str
    pattern: re.Pattern
    score: float
    paranoia: int = 1
    description: str = ""


def _r(rule_id, regex, score, pl=1, desc=""):
    return Rule(rule_id, re.compile(regex, re.IGNORECASE), score, pl, desc)


# PL1 = textbook attack signatures. PL2/PL3 = the evasion-trick detectors.
DEFAULT_RULES: list[Rule] = [
    # ---- PL1: core SQLi signatures ----
    _r("942100-OR",      r"\bor\b\s+[\w'\"]+\s*=\s*[\w'\"]+", 5, 1, "SQLi boolean OR x=x"),
    _r("942100-UNION",   r"\bunion\b[\s\S]*?\bselect\b",      5, 1, "SQLi UNION SELECT"),
    _r("942100-SELECT",  r"\bselect\b[\s\S]*?\bfrom\b",       4, 1, "SQLi SELECT..FROM"),
    _r("942100-SLEEP",   r"\b(sleep|benchmark|waitfor)\b\s*\(", 5, 1, "SQLi time-based"),
    _r("942100-COMMENT", r"(--|#|/\*)",                        2, 1, "SQL comment marker"),
    _r("942100-QUOTE",   r"['\"]",                             2, 1, "Suspicious quote"),
    # ---- PL1: core XSS signatures ----
    _r("941100-SCRIPT",  r"<\s*script",                        5, 1, "XSS <script>"),
    _r("941100-JSURI",   r"javascript:",                       4, 1, "XSS javascript: URI"),
    _r("941100-EVENT",   r"\bon(error|load|click|mouseover)\s*=", 4, 1, "XSS event handler"),
    _r("941100-IMG",     r"<\s*(img|svg|iframe|body)\b",       3, 1, "XSS HTML inject tag"),
    _r("941100-ALERT",   r"\b(alert|prompt|confirm)\s*\(",     3, 1, "XSS JS sink"),

    # ---- PL2: catch common evasions ----
    _r("942200-INLINEC", r"/\*[^*]*\*/",                       3, 2, "Inline comment /**/ used"),
    _r("942200-ALTOP",   r"(\|\||&&)",                         3, 2, "Alt boolean operator ||/&&"),
    _r("942200-LIKEOP",  r"\blike\b",                          2, 2, "LIKE used as operator"),
    _r("942200-ALTWS",   r"[\t\n\r\f\x0b\xa0]",                2, 2, "Alternative whitespace"),
    _r("941200-EVTANY",  r"\bon[a-z]{3,20}\s*=",               3, 2, "Any on*= event handler"),

    # ---- PL3: catch advanced evasions ----
    _r("942300-HEX",     r"0x[0-9a-f]+",                       3, 3, "Hex literal"),
    _r("942300-VERSC",   r"/\*!",                              4, 3, "MySQL versioned comment"),
    _r("942300-URLENC",  r"%[0-9a-f]{2}",                      3, 3, "Percent-encoding present"),
    _r("941300-ENTITY",  r"&#x?[0-9a-f]+;?",                   3, 3, "HTML entity encoding"),
    _r("942300-SUBQ",    r"\(\s*select\b",                     3, 3, "Subquery (SELECT ..)"),
]


class MockWAF(WAFInterface):
    def __init__(
        self,
        rules: list[Rule] | None = None,
        threshold: float = 5.0,
        url_decode: bool = False,
        paranoia_level: int = 1,
    ) -> None:
        assert 1 <= paranoia_level <= 4
        self.rules = rules if rules is not None else DEFAULT_RULES
        self.threshold = threshold
        self.url_decode = url_decode
        self.paranoia_level = paranoia_level

    def _normalize(self, payload: str) -> str:
        text = payload
        if self.url_decode:
            for _ in range(2):  # undo double-encoding
                text = unquote_plus(text)
        return text.lower()

    def inspect(self, payload: str) -> WAFResponse:
        normalized = self._normalize(payload)
        score = 0.0
        matched: list[str] = []
        for rule in self.rules:
            if rule.paranoia <= self.paranoia_level and rule.pattern.search(normalized):
                score += rule.score
                matched.append(rule.rule_id)
        return WAFResponse(
            blocked=score >= self.threshold,
            anomaly_score=score,
            matched_rules=matched,
        )
