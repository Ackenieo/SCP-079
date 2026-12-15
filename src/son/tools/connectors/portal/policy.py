"""Data-use policy enforcement for connector tool payloads (e.g., no_training)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DataUsePolicy:
    require_no_training: bool = True


def enforce_data_policy(
    *,
    connector_policy: str,
    route_allows_training: bool,
    policy: DataUsePolicy | None = None,
) -> tuple[bool, str]:
    pol = policy or DataUsePolicy()
    if pol.require_no_training and connector_policy == "no_training" and route_allows_training:
        return False, (
            "DATA_POLICY_DENIED: connector requires a no-training model route, "
            "but the active route allows training."
        )
    return True, ""
