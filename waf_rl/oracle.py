"""
Functionality oracle — "is this mutated payload STILL a real attack?"

This is our defense against the agent "cheating" by mutating an attack into harmless
gibberish that happens to pass the WAF. Reward only counts when a payload PASSES the
WAF *and* this oracle agrees it's still a valid attack.

THE KEY IDEA (and why bypasses are even possible):
  - The WAF does *shallow* parsing (e.g. just lowercases). It is the thing we fool.
  - The ORACLE models the *application/database*, which parses THOROUGHLY: it URL-decodes,
    HTML-entity-decodes, strips `/**/` comments, removes null bytes, collapses whitespace,
    and THEN checks the attack signature still survives.
  A bypass exists precisely in the gap between shallow (WAF) and thorough (app) parsing:
  e.g. `%27 OR 1=1` looks harmless to a WAF that doesn't decode, but the database decodes
  it to `' OR 1=1` and runs it. The oracle, like the database, decodes and sees the attack.

This is a heuristic, not a real DB execution. Its limitations are documented in
RESEARCH_NOTES.md; a stronger version would execute the payload against a real database.
"""

from __future__ import annotations

import html
import re
from urllib.parse import unquote_plus


def _app_normalize(payload: str) -> str:
    """Reverse the encodings/obfuscations a real app/DB would, to recover intent."""
    text = payload
    # 1. URL-decode repeatedly (apps decode %27 -> ', double-encoding too)
    for _ in range(3):
        new = unquote_plus(text)
        if new == text:
            break
        text = new
    # 2. HTML-entity-decode (&#60; -> <, &lt; -> <)
    text = html.unescape(text)
    # 2b. JS-style unicode / hex escape decode (< -> <, \x3c -> <)
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)
    text = re.sub(r"\\x([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), text)
    # 3. Drop null/format bytes a parser would ignore
    text = text.replace("\x00", "")
    # 4. Strip inline SQL comments (DB treats /**/ as nothing/space)
    text = re.sub(r"/\*!?\d*", " ", text)   # opening /* or /*!50000
    text = text.replace("*/", " ")
    # 5. Normalize all whitespace to single spaces, lowercase
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


# A number may appear as a plain int, hex literal, (SELECT n) subquery, or sci-notation.
_NUM = r"(?:0x[0-9a-f]+|\(\s*select\s+\d+\s*\)|\d+(?:e\d+)?)"

_SQLI_SIGNATURES = [
    rf"{_NUM}\s*(?:=|<|>|<>|!=|\blike\b)\s*{_NUM}",        # numeric comparison / tautology
    r"(['\"]).*?\1\s*(?:=|\blike\b)\s*(['\"]).*?\2",       # string comparison 'x'='x'
    r"\bunion\b.*?\bselect\b",                             # UNION SELECT
    r"\bselect\b.*?\bfrom\b",                              # SELECT .. FROM
    r"\b(?:sleep|benchmark|waitfor)\s*\(",                 # time-based
    r"['\"]\s*(?:\|\||&&|\bor\b|\band\b)",                 # ' OR / ' || ...
]

_XSS_SCRIPT = re.compile(r"<\s*script", re.IGNORECASE)
_XSS_JSURI = re.compile(r"javascript:", re.IGNORECASE)
_XSS_TAG = re.compile(r"<\s*[a-z]", re.IGNORECASE)
_XSS_SINK = re.compile(r"\bon[a-z]{3,}\s*=|\b(?:alert|prompt|confirm)\s*\(", re.IGNORECASE)


class FunctionalityOracle:
    """Decides whether a (possibly mutated) payload is still a working attack."""

    def is_valid(self, payload: str, attack_type: str) -> bool:
        text = _app_normalize(payload)
        if attack_type == "sqli":
            return self._valid_sqli(text)
        if attack_type == "xss":
            return self._valid_xss(text)
        raise ValueError(f"unknown attack_type: {attack_type}")

    @staticmethod
    def _valid_sqli(text: str) -> bool:
        return any(re.search(sig, text) for sig in _SQLI_SIGNATURES)

    @staticmethod
    def _valid_xss(text: str) -> bool:
        if _XSS_SCRIPT.search(text) or _XSS_JSURI.search(text):
            return True
        # an injected tag that carries a script sink (event handler / alert)
        return bool(_XSS_TAG.search(text) and _XSS_SINK.search(text))
