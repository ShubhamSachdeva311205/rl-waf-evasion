"""
The mutation registry = the agent's ACTION SPACE.

Every mutation is collected into one ordered list. The agent picks an integer
action `a`; we apply `MUTATIONS[a]` to the current payload. That ordered list IS the
`gymnasium.spaces.Discrete(N)` action space.

Each entry is tagged with:
  - category : "sqli" | "xss" | "encoding"  (for analysis / per-attack metrics)
  - preserves: True if the move is provably semantics-preserving by construction
               (informational; the functionality oracle is the real guarantee)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from . import encoding, sqli, xss

MutationFn = Callable[[str, random.Random], str]


@dataclass(frozen=True)
class Mutation:
    name: str
    category: str          # "sqli" | "xss" | "encoding"
    fn: MutationFn
    preserves: bool = True  # semantics-preserving by construction?

    def apply(self, payload: str, rng: random.Random) -> str:
        return self.fn(payload, rng)


# Order defines the action indices. Treat as append-only once a model is trained.
MUTATIONS: list[Mutation] = [
    # --- encoding (generic) ---
    Mutation("encoding.url_encode_special", "encoding", encoding.url_encode_special, True),
    Mutation("encoding.url_encode_all",     "encoding", encoding.url_encode_all,     True),
    Mutation("encoding.double_url_encode",  "encoding", encoding.double_url_encode,  False),
    Mutation("encoding.html_entity_encode", "encoding", encoding.html_entity_encode, True),
    Mutation("encoding.mixed_case",         "encoding", encoding.mixed_case,         False),
    # --- SQLi (token-aware, mostly semantics-preserving) ---
    Mutation("sqli.inline_comment_spaces",  "sqli", sqli.inline_comment_spaces,  True),
    Mutation("sqli.whitespace_swap",        "sqli", sqli.whitespace_swap,        True),
    Mutation("sqli.operator_swap",          "sqli", sqli.operator_swap,          True),
    Mutation("sqli.random_case",            "sqli", sqli.random_case,            True),
    Mutation("sqli.logical_invariant",      "sqli", sqli.logical_invariant,      True),
    Mutation("sqli.change_tautologies",     "sqli", sqli.change_tautologies,     True),
    Mutation("sqli.swap_int_repr",          "sqli", sqli.swap_int_repr,          True),
    Mutation("sqli.comment_split_keywords", "sqli", sqli.comment_split_keywords, False),
    Mutation("sqli.versioned_comment",      "sqli", sqli.versioned_comment,      True),
    # --- XSS ---
    Mutation("xss.slash_instead_of_space",  "xss", xss.slash_instead_of_space,  True),
    Mutation("xss.tag_case_break",          "xss", xss.tag_case_break,          True),
    Mutation("xss.insert_null_byte",        "xss", xss.insert_null_byte,        False),
    Mutation("xss.event_handler_swap",      "xss", xss.event_handler_swap,      True),
    Mutation("xss.split_script_tag",        "xss", xss.split_script_tag,        False),
]

N_ACTIONS = len(MUTATIONS)

# Extended action space = the canonical 19 + 4 newer obfuscations. Kept SEPARATE so
# existing models (trained on the 19-action space) stay valid; opt in by passing
# `mutations=EXTENDED_MUTATIONS` to WafEvasionEnv. See train_fleet.py --extended.
EXTENDED_MUTATIONS: list[Mutation] = MUTATIONS + [
    Mutation("encoding.unicode_escape",          "encoding", encoding.unicode_escape,        False),
    Mutation("sqli.scientific_notation",         "sqli", sqli.scientific_notation,           True),
    Mutation("sqli.comment_split_all_keywords",  "sqli", sqli.comment_split_all_keywords,    False),
    Mutation("xss.alt_tag_vector",               "xss", xss.alt_tag_vector,                  True),
]
N_ACTIONS_EXTENDED = len(EXTENDED_MUTATIONS)


def apply_action(action: int, payload: str, rng: random.Random) -> tuple[str, str]:
    """Apply mutation #action to payload. Returns (new_payload, mutation_name)."""
    mutation = MUTATIONS[action]
    return mutation.apply(payload, rng), mutation.name
