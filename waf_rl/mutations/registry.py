"""
The mutation registry = the agent's ACTION SPACE.

We collect every mutation into one ordered list. The agent picks an integer action
`a` in [0, N); we look up `MUTATIONS[a]` and apply it to the current payload. That
ordered list IS the `gymnasium.spaces.Discrete(N)` action space the env exposes.

Keeping it as a flat, ordered, named list (rather than scattered functions) is what
makes the action space inspectable: we can print which move the agent chose, count
how often each is used, and explain its learned strategy afterward.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from . import encoding, sqli, xss

MutationFn = Callable[[str, random.Random], str]


@dataclass(frozen=True)
class Mutation:
    name: str          # human-readable label, e.g. "sqli.inline_comment_spaces"
    category: str      # "sqli" | "xss" | "encoding"
    fn: MutationFn     # the transform itself

    def apply(self, payload: str, rng: random.Random) -> str:
        return self.fn(payload, rng)


# The order here defines the action indices. Append-only is friendliest for
# reproducibility (don't reorder mid-project, or old trained models break).
MUTATIONS: list[Mutation] = [
    # --- encoding (generic) ---
    Mutation("encoding.url_encode_special", "encoding", encoding.url_encode_special),
    Mutation("encoding.url_encode_all",     "encoding", encoding.url_encode_all),
    Mutation("encoding.double_url_encode",  "encoding", encoding.double_url_encode),
    Mutation("encoding.html_entity_encode", "encoding", encoding.html_entity_encode),
    Mutation("encoding.mixed_case",         "encoding", encoding.mixed_case),
    # --- SQLi ---
    Mutation("sqli.inline_comment_spaces",  "sqli", sqli.inline_comment_spaces),
    Mutation("sqli.versioned_comment",      "sqli", sqli.versioned_comment),
    Mutation("sqli.operator_swap",          "sqli", sqli.operator_swap),
    Mutation("sqli.whitespace_swap",        "sqli", sqli.whitespace_swap),
    Mutation("sqli.comment_split_keywords", "sqli", sqli.comment_split_keywords),
    Mutation("sqli.equals_to_like",         "sqli", sqli.equals_to_like),
    # --- XSS ---
    Mutation("xss.slash_instead_of_space",  "xss", xss.slash_instead_of_space),
    Mutation("xss.tag_case_break",          "xss", xss.tag_case_break),
    Mutation("xss.insert_null_byte",        "xss", xss.insert_null_byte),
    Mutation("xss.event_handler_swap",      "xss", xss.event_handler_swap),
    Mutation("xss.split_script_tag",        "xss", xss.split_script_tag),
]

N_ACTIONS = len(MUTATIONS)


def apply_action(action: int, payload: str, rng: random.Random) -> tuple[str, str]:
    """Apply mutation #action to payload. Returns (new_payload, mutation_name)."""
    mutation = MUTATIONS[action]
    return mutation.apply(payload, rng), mutation.name
