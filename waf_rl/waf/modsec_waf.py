"""
ModSecurityWAF — the REAL firewall, behind the same WAFInterface as MockWAF.

This talks over HTTP to a ModSecurity + OWASP CRS container (see docker/). Because it
implements the identical `inspect()` contract, you can train/evaluate against the real
CRS by swapping `MockWAF(...)` for `ModSecurityWAF(...)` and changing nothing else.

How it reads a verdict:
  * blocked      -> the WAF returns HTTP 403 (CRS blocked the request)
  * anomaly_score-> read from the `X-WAF-Anomaly-Score` response header that our custom
                    rule (docker/custom-rules.conf) exposes. If that header is absent
                    (header rule not loaded), we fall back to a coarse score:
                    threshold when blocked, 0 when allowed (boolean/sparse mode).

NOTE: requires the Docker container running (see scripts/run_modsec.sh). It is the only
part of the project that needs Docker; everything else runs against MockWAF.
"""

from __future__ import annotations

import requests

from .base import WAFInterface, WAFResponse


class ModSecurityWAF(WAFInterface):
    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        param: str = "q",
        threshold: float = 5.0,
        timeout: float = 5.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.param = param
        self.threshold = threshold
        self.timeout = timeout

    def inspect(self, payload: str) -> WAFResponse:
        try:
            resp = requests.get(
                self.base_url + "/",
                params={self.param: payload},
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            raise RuntimeError(
                f"Could not reach ModSecurity at {self.base_url}. Is the container up? "
                f"(scripts/run_modsec.sh)  Original error: {e}"
            ) from e

        blocked = resp.status_code == 403

        # Prefer the real anomaly score if our custom rule exposed it as a header.
        score_header = resp.headers.get("X-WAF-Anomaly-Score")
        if score_header is not None:
            try:
                score = float(score_header)
            except ValueError:
                score = self.threshold if blocked else 0.0
        else:
            score = self.threshold if blocked else 0.0

        # CRS rule ids that fired, if exposed (optional, for parity with MockWAF logs).
        matched = [r for r in resp.headers.get("X-WAF-Matched-Rules", "").split(",") if r]
        return WAFResponse(blocked=blocked, anomaly_score=score, matched_rules=matched)

    def healthcheck(self) -> bool:
        """Quick check that the container is reachable and behaving like a WAF."""
        benign = self.inspect("hello world")
        attack = self.inspect("' OR 1=1 -- -")
        return (not benign.blocked) and attack.blocked
