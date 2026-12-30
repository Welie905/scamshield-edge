"""Unified 0-100 risk level scale shared across all ScamShield Edge modalities.

Standardized thresholds:
- CRITICAL: >= 75.0
- HIGH:     50.0 – 74.9
- MEDIUM:   25.0 – 49.9
- LOW:      < 25.0
"""

from __future__ import annotations


def score_100_to_risk_level(score_100: float) -> str:
    if score_100 >= 75.0:
        return "CRITICAL"
    if score_100 >= 50.0:
        return "HIGH"
    if score_100 >= 25.0:
        return "MEDIUM"
    return "LOW"


def prob_to_risk_level(prob: float) -> str:
    return score_100_to_risk_level(float(prob) * 100.0)
