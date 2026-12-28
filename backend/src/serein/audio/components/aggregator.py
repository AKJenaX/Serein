"""Deterministic O(N log N) temporal component aggregation from SoundEvent records.

Identity rule:
- Preserves original model class identity `(class_index, class_name)` so distinct
  labels in the same semantic category (e.g., Car, Truck, Motorcycle) are NEVER
  falsely collapsed into one physical source.
- Unknown labels fall back deterministically to `other_environmental` via taxonomy.
"""

from dataclasses import dataclass

from serein.domain.analysis import SoundEvent
from serein.domain.components import (
    ComponentAggregationConfig,
    ComponentConfidence,
    ComponentOccurrence,
    TemporalProfile,
)
from serein.domain.taxonomy import MappingProvenance, TaxonomyCategory, map_label_to_taxonomy

AGGREGATOR_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class AggregatedCandidate:
    component_id: str
    category: TaxonomyCategory
    taxonomy_provenance: MappingProvenance
    label: str
    class_index: int
    source_labels: list[str]
    confidence: ComponentConfidence
    occurrences: list[ComponentOccurrence]
    recording_duration_s: float
    first_onset_s: float
    last_offset_s: float
    active_duration_s: float
    span_duration_s: float
    relative_activity: float
    temporal_profile: TemporalProfile


def _classify_temporal_profile(
    *,
    relative_activity: float,
    span_ratio: float,
    active_duration_s: float,
    occurrence_count: int,
    config: ComponentAggregationConfig,
) -> TemporalProfile:
    if (
        relative_activity >= config.continuous_activity_ratio
        and span_ratio >= config.continuous_span_ratio
    ):
        return "continuous"
    if occurrence_count >= config.intermittent_min_occurrences:
        return "intermittent"
    if active_duration_s <= config.transient_max_duration_s:
        return "transient"
    return "intermittent"


def _union_duration(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    cur_s, cur_e = ordered[0]
    total = 0.0
    for s, e in ordered[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def aggregate_events_to_components(
    events: list[SoundEvent],
    *,
    recording_duration_s: float,
    config: ComponentAggregationConfig | None = None,
) -> list[AggregatedCandidate]:
    """Aggregate SoundEvents into temporally structured component candidates.

    Runs in O(N log N) via a single global sort followed by one linear grouping sweep.
    """
    if recording_duration_s <= 0.0:
        raise ValueError("recording_duration_s must be strictly positive.")
    if not events:
        return []

    cfg = config or ComponentAggregationConfig()

    # Deterministic deduplication by event_id before filtering or sorting.
    # Identical duplicates are kept once; conflicting duplicates raise ValueError.
    seen_events: dict[str, tuple[object, ...]] = {}
    unique_events: list[SoundEvent] = []
    for ev in events:
        if not ev.event_id or not ev.event_id.strip():
            raise ValueError("SoundEvent event_id must not be empty.")
        sig = (
            ev.class_index,
            ev.class_name,
            ev.start_s,
            ev.end_s,
            ev.duration_seconds,
            ev.confidence,
            ev.peak_score,
            ev.mean_score,
            ev.first_frame_index,
            ev.last_frame_index,
            ev.frame_count,
        )
        prev_sig = seen_events.get(ev.event_id)
        if prev_sig is None:
            seen_events[ev.event_id] = sig
            unique_events.append(ev)
        elif prev_sig != sig:
            raise ValueError(
                f"Conflicting duplicate SoundEvent records detected for event_id '{ev.event_id}'."
            )

    eligible = [
        ev
        for ev in unique_events
        if ev.confidence >= cfg.min_confidence
        and ev.duration_seconds >= cfg.min_occurrence_duration_s
    ]
    if not eligible:
        return []

    # Single O(N log N) sort grouping identical (class_index, class_name) chronologically
    eligible.sort(
        key=lambda e: (e.class_index, e.class_name, e.start_s, -e.confidence, e.event_id)
    )

    # Linear sweep emitting groups
    raw_groups: list[list[SoundEvent]] = []
    cur_group: list[SoundEvent] = [eligible[0]]
    cur_key = (eligible[0].class_index, eligible[0].class_name)
    for ev in eligible[1:]:
        key = (ev.class_index, ev.class_name)
        if key == cur_key:
            cur_group.append(ev)
        else:
            raw_groups.append(cur_group)
            cur_group = [ev]
            cur_key = key
    raw_groups.append(cur_group)

    staged: list[tuple[float, float, str, str, AggregatedCandidate]] = []
    tol = 0.005

    for group in raw_groups:
        first_ev = group[0]
        tax = map_label_to_taxonomy(first_ev.class_index, first_ev.class_name)

        # Consolidate occurrences separated by <= cfg.merge_gap_s while preserving all source IDs.
        buckets: list[list[SoundEvent]] = [[group[0]]]
        bucket_end = min(recording_duration_s, group[0].end_s)
        for ev in group[1:]:
            ev_end = min(recording_duration_s, ev.end_s)
            if ev.start_s - bucket_end <= cfg.merge_gap_s:
                buckets[-1].append(ev)
                bucket_end = max(bucket_end, ev_end)
            else:
                buckets.append([ev])
                bucket_end = ev_end

        occurrences: list[ComponentOccurrence] = []
        for b in buckets:
            b_start = round(max(0.0, min(e.start_s for e in b)), 3)
            b_end = round(min(recording_duration_s + tol, max(e.end_s for e in b)), 3)
            # Clamp cleanly to recording_duration_s when within floating-point rounding tolerance.
            b_end = min(round(recording_duration_s, 3), b_end) if recording_duration_s >= 0.01 else min(recording_duration_s, b_end)
            if b_end <= b_start:
                continue
            b_dur_sum = sum(max(1e-6, e.duration_seconds) for e in b)
            b_conf = sum(e.confidence * max(1e-6, e.duration_seconds) for e in b) / b_dur_sum
            occurrences.append(
                ComponentOccurrence(
                    start_s=b_start,
                    end_s=b_end,
                    confidence=round(min(1.0, max(0.0, b_conf)), 4),
                    source_event_ids=sorted(e.event_id for e in b),
                    first_frame_index=min(e.first_frame_index for e in b),
                    last_frame_index=max(e.last_frame_index for e in b),
                )
            )

        if not occurrences:
            continue

        dur_weights = [max(1e-6, e.duration_seconds) for e in group]
        weight_sum = sum(dur_weights)
        peak_score = max(e.peak_score for e in group)
        mean_score = sum(e.mean_score * w for e, w in zip(group, dur_weights)) / weight_sum
        agg_score = 0.5 * peak_score + 0.5 * mean_score

        confidence = ComponentConfidence(
            peak_score=round(min(1.0, max(0.0, peak_score)), 4),
            mean_score=round(min(1.0, max(0.0, mean_score)), 4),
            aggregated_score=round(min(1.0, max(0.0, agg_score)), 4),
            detection_count=len(group),
            aggregation_method="duration_weighted_mean_with_peak",
        )

        first_onset = round(min(o.start_s for o in occurrences), 3)
        last_offset = round(max(o.end_s for o in occurrences), 3)
        span_dur = round(max(0.0, last_offset - first_onset), 3)
        active_dur = round(_union_duration([(o.start_s, o.end_s) for o in occurrences]), 3)
        rel_activity = round(min(1.0, max(0.0, active_dur / recording_duration_s)), 4)
        span_ratio = min(1.0, max(0.0, span_dur / recording_duration_s))

        temporal_profile = _classify_temporal_profile(
            relative_activity=rel_activity,
            span_ratio=span_ratio,
            active_duration_s=active_dur,
            occurrence_count=len(occurrences),
            config=cfg,
        )

        placeholder = AggregatedCandidate(
            component_id="",
            category=tax.category,
            taxonomy_provenance=tax.provenance,
            label=first_ev.class_name,
            class_index=first_ev.class_index,
            source_labels=[first_ev.class_name],
            confidence=confidence,
            occurrences=occurrences,
            recording_duration_s=recording_duration_s,
            first_onset_s=first_onset,
            last_offset_s=last_offset,
            active_duration_s=active_dur,
            span_duration_s=span_dur,
            relative_activity=rel_activity,
            temporal_profile=temporal_profile,
        )
        staged.append(
            (first_onset, -confidence.aggregated_score, tax.category, first_ev.class_name, placeholder)
        )

    staged.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    result: list[AggregatedCandidate] = []
    for idx, (_onset, _neg_c, _cat, _lbl, cand) in enumerate(staged, start=1):
        result.append(
            AggregatedCandidate(
                component_id=f"cmp_{idx:04d}",
                category=cand.category,
                taxonomy_provenance=cand.taxonomy_provenance,
                label=cand.label,
                class_index=cand.class_index,
                source_labels=cand.source_labels,
                confidence=cand.confidence,
                occurrences=cand.occurrences,
                recording_duration_s=cand.recording_duration_s,
                first_onset_s=cand.first_onset_s,
                last_offset_s=cand.last_offset_s,
                active_duration_s=cand.active_duration_s,
                span_duration_s=cand.span_duration_s,
                relative_activity=cand.relative_activity,
                temporal_profile=cand.temporal_profile,
            )
        )
    return result
