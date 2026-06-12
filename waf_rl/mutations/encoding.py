"""
Encoding mutations — generic obfuscation that applies to BOTH SQLi and XSS.

Each mutation has the signature:   fn(payload: str, rng: random.Random) -> str

The `rng` argument is a seeded random generator passed in by the environment, so
that training runs are reproducible. A mutation may ignore it if it's deterministic.

Why encoding helps: a WAF rule is just a regex looking for a literal pattern like
`<script`. If we send `%3Cscript`, the raw bytes no longer match that regex. The
catch (and the realism) is that good WAFs URL-DECODE before matching — so against
real CRS, plain URL-encoding often won't work and the agent must learn when it does
and doesn't pay off. That trade-off is exactly what we want it to discover.
"""

from __future__ import annotations

import random
from urllib.parse import quote

# Characters worth encoding — punctuation that shows up in attack signatures.
_SPECIAL = set("<>='\"()/;:& ")


def url_encode_special(payload: str, rng: random.Random) -> str:
    """Percent-encode only the 'special' characters, e.g.  <  -> %3C."""
    return "".join(f"%{ord(c):02X}" if c in _SPECIAL else c for c in payload)


def url_encode_all(payload: str, rng: random.Random) -> str:
    """Percent-encode every character (very aggressive)."""
    return quote(payload, safe="")


def double_url_encode(payload: str, rng: random.Random) -> str:
    """Encode once, then encode the percent signs again:  <  -> %3C -> %253C.

    Defeats WAFs that decode exactly once; the attack still works on apps that
    decode twice (a surprisingly common bug)."""
    once = "".join(f"%{ord(c):02X}" if c in _SPECIAL else c for c in payload)
    return once.replace("%", "%25")


def html_entity_encode(payload: str, rng: random.Random) -> str:
    """HTML-decimal-encode special chars:  <  -> &#60;  (browser decodes it back).

    Useful for XSS contexts where the browser will render the entities."""
    return "".join(f"&#{ord(c)};" if c in _SPECIAL else c for c in payload)


def mixed_case(payload: str, rng: random.Random) -> str:
    """Randomly flip the case of letters:  alert -> aLeRt.

    Note: weak against WAFs that lowercase first (like our MockWAF) — included so
    the agent can LEARN that it's ineffective there, and effective elsewhere."""
    return "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in payload)


# --- extended action space (see registry.EXTENDED_MUTATIONS) ---------------

def unicode_escape(payload: str, rng: random.Random) -> str:
    """Encode specials as JS-style \\uXXXX:  <  ->  \\u003c.

    Dodges WAF rules that look for `%XX` or `&#..;` encodings specifically, since
    this is a *different* encoding. A JS sink decodes it back, and our oracle now
    reverses it too (so it still counts as a real attack)."""
    return "".join(f"\\u{ord(c):04x}" if c in _SPECIAL else c for c in payload)
