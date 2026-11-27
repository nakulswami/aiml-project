"""Transparent risk scoring that combines model, behaviour and anomaly signals.

The trained classifier remains the primary signal.  Behavioural deviations and
the unsupervised anomaly score can raise review priority, but the final score
is a documented weighted heuristic - **not** a calibrated probability of fraud.
Every component is returned with the score so a reviewer can see why a
transaction was prioritised.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scripts.config import (
    MODEL_DECISION_THRESHOLD,
    RISK_THRESHOLDS,
    RISK_WEIGHTS,
)

RISK_BANDS = [
    (0.0, RISK_THRESHOLDS["low"], "Low", "Approve"),
    (RISK_THRESHOLDS["low"], RISK_THRESHOLDS["medium"], "Moderate", "Monitor"),
    (RISK_THRESHOLDS["medium"], RISK_THRESHOLDS["high"], "High", "Manual review"),
    (RISK_THRESHOLDS["high"], 100.0, "Critical", "Block and review"),
]


def risk_band(score: float) -> dict[str, Any]:
    """Map a 0-100 risk score to a band and recommended action."""

    score = float(np.clip(score, 0.0, 100.0))
    for lower, upper, label, action in RISK_BANDS:
        if score < upper or (upper == 100.0 and score <= 100.0):
            return {
                "label": label,
                "action": action,
                "lower": lower,
                "upper": upper,
            }
    return {"label": "Critical", "action": "Block and review", "lower": 75.0, "upper": 100.0}


def combine_risk(
    fraud_probability: float,
    behaviour_score: float,
    anomaly_score: float,
    has_behaviour_history: bool = True,
    decision_threshold: float = MODEL_DECISION_THRESHOLD,
) -> dict[str, Any]:
    """Combine the three signals into an auditable 0-100 risk score.

    Weights come from ``scripts.config.RISK_WEIGHTS``.  When a customer has no
    usable history the behavioural weight is redistributed proportionally so a
    new customer is not automatically treated as safe or fraudulent.
    """

    probability = float(np.clip(fraud_probability, 0.0, 1.0))
    behaviour = float(np.clip(behaviour_score, 0.0, 100.0))
    anomaly = float(np.clip(anomaly_score, 0.0, 100.0))

    model_component = probability * 100.0
    weights = dict(RISK_WEIGHTS)
    if not has_behaviour_history:
        active_weight = weights["model"] + weights["anomaly"]
        weights = {
            "model": weights["model"] / active_weight,
            "behaviour": 0.0,
            "anomaly": weights["anomaly"] / active_weight,
        }

    weighted = (
        weights["model"] * model_component
        + weights["behaviour"] * behaviour
        + weights["anomaly"] * anomaly
    )

    # Transparent escalation: if the supervised model itself flags fraud at the
    # configured threshold, the case cannot be labelled low risk.
    escalation: list[str] = []
    if probability >= decision_threshold:
        minimum = 60.0 if probability < 0.80 else 80.0
        if weighted < minimum:
            escalation.append(
                f"Raised to {minimum:.0f} because the model probability "
                f"({probability:.1%}) is at or above the fraud threshold."
            )
            weighted = minimum

    score = float(np.clip(weighted, 0.0, 100.0))
    band = risk_band(score)
    if has_behaviour_history:
        method = (
            "Weighted heuristic: model probability (65%), behavioural deviation "
            "(25%) and anomaly percentile (10%). Not a calibrated probability."
        )
    else:
        method = (
            "New customer: no behavioural baseline. Model probability "
            f"({weights['model']:.1%}) and anomaly percentile "
            f"({weights['anomaly']:.1%}) are reweighted. "
            "Not a calibrated probability."
        )
    return {
        "score": round(score, 1),
        "band": band["label"],
        "action": band["action"],
        "predicted_fraud": bool(probability >= decision_threshold),
        "components": {
            "model_probability": round(probability, 6),
            "model_component": round(model_component, 1),
            "behaviour_score": round(behaviour, 1),
            "anomaly_score": round(anomaly, 1),
        },
        "weights_used": {key: round(value, 4) for key, value in weights.items()},
        "escalation": escalation,
        "method": method,
    }


def priority_rank(score: float) -> int:
    """Return 1-4 for sorting alerts (4 = most urgent)."""

    label = risk_band(score)["label"]
    return {"Low": 1, "Moderate": 2, "High": 3, "Critical": 4}[label]
