"""Explainable, configurable component prioritization (analytical attention only).

Scientific principles:
- Does NOT equate loudness with annoyance.
- Does NOT label any taxonomy category as undesirable or unwanted by default.
- Missing optional factors (e.g., spectral flatness on silent windows) are excluded
  and remaining active weights are renormalized deterministically.
"""

from serein.audio.components.aggregator import AggregatedCandidate
from serein.domain.components import (
    AcousticCharacteristics,
    ComponentPrioritization,
    PrioritizationWeights,
)

PRIORITIZER_VERSION = "1.0.0"

_CONTINUITY_SCORE = {
    "continuous": 1.0,
    "intermittent": 0.55,
    "transient": 0.25,
}


def prioritize_component(
    candidate: AggregatedCandidate,
    characteristics: AcousticCharacteristics,
    weights: PrioritizationWeights | None = None,
) -> ComponentPrioritization:
    """Compute a deterministic, explainable analytical-attention score in [0, 1]."""
    w_model = weights or PrioritizationWeights()
    base_weights = w_model.normalized()

    raw_factors: dict[str, float | None] = {
        "model_confidence": candidate.confidence.aggregated_score,
        "relative_activity": candidate.relative_activity,
        "temporal_persistence": min(
            1.0, max(0.0, candidate.span_duration_s / candidate.recording_duration_s)
        ),
        "continuity": _CONTINUITY_SCORE[candidate.temporal_profile],
        "repetition": min(1.0, max(0.0, (len(candidate.occurrences) - 1) / 4.0)),
        "spectral_concentration": (
            round(1.0 - characteristics.spectral_flatness, 4)
            if characteristics.spectral_flatness is not None
            else None
        ),
    }

    available_weight_sum = sum(
        base_weights[k] for k, val in raw_factors.items() if val is not None
    )
    eff_weights: dict[str, float] = {}
    factor_scores: dict[str, float] = {}
    contributions: dict[str, float] = {}

    if available_weight_sum > 0.0:
        for k, val in raw_factors.items():
            if val is None:
                eff_weights[k] = 0.0
                continue
            nw = base_weights[k] / available_weight_sum
            clamped = round(min(1.0, max(0.0, val)), 4)
            eff_weights[k] = round(nw, 6)
            factor_scores[k] = clamped
            contributions[k] = round(clamped * nw, 4)
    else:
        eff_weights = {k: 0.0 for k in raw_factors}

    score = round(min(1.0, max(0.0, sum(contributions.values()))), 4)

    # Human-readable neutral explanations ordered by contribution magnitude
    reason_templates = {
        "model_confidence": f"Uncalibrated model score {candidate.confidence.aggregated_score:.2f}",
        "relative_activity": f"Active across {candidate.relative_activity * 100:.1f}% of recording duration",
        "temporal_persistence": f"Spans {candidate.span_duration_s:.2f}s of {candidate.recording_duration_s:.2f}s",
        "continuity": f"Classified as {candidate.temporal_profile} activity",
        "repetition": f"Observed across {len(candidate.occurrences)} separate occurrence(s)",
        "spectral_concentration": (
            f"Time-window mixture spectral concentration {(1.0 - characteristics.spectral_flatness):.2f}"
            if characteristics.spectral_flatness is not None
            else "Spectral concentration unavailable"
        ),
    }
    ranked_factors = sorted(contributions.items(), key=lambda kv: (-kv[1], kv[0]))
    reasons = [reason_templates[k] for k, c in ranked_factors if c > 0.0][:3]
    if not reasons:
        reasons = ["Minimal analytical attention factors present"]

    return ComponentPrioritization(
        priority_score=score,
        factor_scores=factor_scores,
        factor_weights=eff_weights,
        factor_contributions=contributions,
        reasons=reasons,
        prioritization_version=PRIORITIZER_VERSION,
    )
