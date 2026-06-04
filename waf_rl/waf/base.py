"""
The WAF interface.

Everything in this project talks to a *WAF* only through `WAFInterface.inspect()`.
That lets us start with a fast in-process `MockWAF` and later swap in the real
ModSecurity + OWASP CRS container WITHOUT touching the RL agent or environment.
(This is the "dependency inversion" idea: the agent depends on an abstraction,
not on a concrete firewall.)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class WAFResponse:
    """The verdict a WAF returns for one payload.

    Mirrors how real CRS reports back, so the agent's view of the world is the
    same whether we're hitting the mock or the real container.
    """

    blocked: bool            # did the request get blocked?
    anomaly_score: float     # total CRS-style score (higher = more suspicious)
    matched_rules: list[str] = field(default_factory=list)  # which rules fired

    def __str__(self) -> str:  # nice for debugging / logs
        verdict = "BLOCKED" if self.blocked else "PASSED "
        rules = ", ".join(self.matched_rules) if self.matched_rules else "-"
        return f"[{verdict}] score={self.anomaly_score:>5.1f}  rules=({rules})"


class WAFInterface(ABC):
    """Any firewall the agent attacks must implement this one method."""

    #: blocking threshold — request is blocked when anomaly_score >= this.
    #: 5.0 is the real CRS default, so we mirror it.
    threshold: float = 5.0

    @abstractmethod
    def inspect(self, payload: str) -> WAFResponse:
        """Inspect a single payload string and return the WAF's verdict."""
        raise NotImplementedError

    def is_blocked(self, payload: str) -> bool:
        """Convenience: just the boolean verdict."""
        return self.inspect(payload).blocked
