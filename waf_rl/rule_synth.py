"""
Rule synthesis — the DEFENSIVE half of the loop (GenXSS-style).

The RL agent discovers payloads that slip past the WAF. This module closes the
loop: given those winning bypasses (plus a corpus of known-benign traffic), it
AUTO-GENERATES new detection rules that re-block the bypasses while leaving normal
traffic alone.

Strategy (deliberately simple and EXPLAINABLE):
  1. Keep a library of human-readable candidate regex features — the tell-tale
     signs of evasion (inline comments `/**/`, alt operators `||`/`&&`, hex
     literals, versioned comments `/*!`, HTML entities, split tags, ...).
  2. For each candidate measure two things on NORMALIZED text (lower-cased +
     URL-decoded, exactly like MockWAF sees it):
        - coverage    : how many discovered bypasses it matches
        - benign hits : how many known-good strings it matches (false positives)
  3. Discard any candidate that hits benign traffic. From the rest, greedily pick
     the highest-coverage feature, mark those bypasses covered, repeat until all
     bypasses are covered (or nothing more helps).

Each surviving feature becomes a `Rule` (paranoia=1, score=5) so a single match
blocks at the CRS default threshold of 5. IDs are CUSTOM-9001, 9002, ...
"""

from __future__ import annotations

import re
from urllib.parse import unquote_plus

from .waf.mock_waf import Rule

# (regex, human description) — the discriminative-feature library.
# Order is irrelevant; greedy coverage decides which get used.
CANDIDATE_FEATURES: list[tuple[str, str]] = [
    (r"/\*.*?\*/",                 "Inline SQL comment /*...*/ used as a separator"),
    (r"/\*!",                      "MySQL versioned comment /*! ... */"),
    (r"\|\||&&",                   "Alternative boolean operator || or &&"),
    (r"0x[0-9a-f]+",               "Hex-encoded integer literal (0x..)"),
    (r"\(\s*select\b",             "Inline subquery ( SELECT .. )"),
    (r"&#x?[0-9a-f]+;?",           "HTML entity encoding (&#..;)"),
    (r"%25",                       "Double URL-encoding (%25..)"),
    (r"%[0-9a-f]{2}",              "Percent-encoded byte (%XX)"),
    (r"[\t\n\r\f\x0b\xa0]",        "Non-standard whitespace separator"),
    (r"\b\d+\s*[<>=]\s*\d+\b",     "Numeric tautology / comparison (e.g. 8=8, 9>1)"),
    (r"on(pointer|animation|focus|toggle|aux)[a-z]*\s*=",
                                   "Uncommon DOM event handler (evasion of on*=)"),
    (r"<[a-z]*<[a-z]+>",           "Split / nested HTML tag (e.g. <scr<x>ipt>)"),
    (r"\x00",                      "Embedded NULL byte inside a token"),
]


def _normalize(text: str, url_decode: bool = True) -> str:
    """Mirror MockWAF._normalize so candidates are scored on what the rule will see."""
    if url_decode:
        for _ in range(2):  # undo double-encoding, same as MockWAF
            text = unquote_plus(text)
    return text.lower()


def synthesize_rules(
    bypass_payloads: list[str],
    benign_corpus: list[str],
    *,
    url_decode: bool = True,
    max_benign_hits: int = 0,
    base_id: int = 9001,
    score: float = 5.0,
) -> list[Rule]:
    """Generate new WAF Rules that re-block `bypass_payloads` without hitting benign.

    Returns a list of `Rule` objects (paranoia=1) ready to append to DEFAULT_RULES.
    """
    norm_bypasses = [_normalize(p, url_decode) for p in bypass_payloads]
    norm_benign = [_normalize(b, url_decode) for b in benign_corpus]

    # Score every candidate feature.
    scored = []  # (covered_set, benign_hits, regex, desc)
    for regex, desc in CANDIDATE_FEATURES:
        pat = re.compile(regex, re.IGNORECASE)
        covered = {i for i, t in enumerate(norm_bypasses) if pat.search(t)}
        benign_hits = sum(1 for t in norm_benign if pat.search(t))
        scored.append((covered, benign_hits, regex, desc))

    # Drop anything that touches benign traffic, or that covers nothing.
    usable = [c for c in scored if c[1] <= max_benign_hits and c[0]]

    # Greedy set-cover: repeatedly take the feature adding the most new coverage.
    remaining = set(range(len(norm_bypasses)))
    chosen: list[tuple[str, str, set]] = []
    while remaining and usable:
        usable.sort(key=lambda c: len(c[0] & remaining), reverse=True)
        covered, _benign, regex, desc = usable[0]
        gain = covered & remaining
        if not gain:
            break
        chosen.append((regex, desc, gain))
        remaining -= gain
        usable = usable[1:]

    rules: list[Rule] = []
    for i, (regex, desc, gain) in enumerate(chosen):
        rules.append(
            Rule(
                rule_id=f"CUSTOM-{base_id + i}",
                pattern=re.compile(regex, re.IGNORECASE),
                score=score,
                paranoia=1,
                description=f"{desc} [auto-synthesized, covers {len(gain)} bypass(es)]",
            )
        )
    return rules
