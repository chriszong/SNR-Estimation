from __future__ import annotations

from dataclasses import dataclass


REJECT = "reject"
REVIEW = "review"
NEEDS_ENHANCEMENT = "needs_enhancement"
CLEAN = "clean"


@dataclass(frozen=True)
class RoutingConfig:
    reject_below: float = 0.0
    review_below: float = 5.0
    enhance_below: float = 20.0


def route_snr(snr_db: float, config: RoutingConfig | None = None) -> str:
    config = config or RoutingConfig()
    if snr_db < config.reject_below:
        return REJECT
    if snr_db < config.review_below:
        return REVIEW
    if snr_db < config.enhance_below:
        return NEEDS_ENHANCEMENT
    return CLEAN
