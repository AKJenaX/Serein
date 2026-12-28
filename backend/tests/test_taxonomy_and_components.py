import csv
import math
import time

import numpy as np
import pytest

from serein.audio.components.aggregator import aggregate_events_to_components
from serein.audio.components.characterizer import characterize_intervals_from_buffer
from serein.audio.components.prioritizer import prioritize_component
from serein.core.config import BACKEND_ROOT
from serein.domain.analysis import SoundEvent
from serein.domain.audio import AudioBuffer, infer_channel_layout
from serein.domain.components import (
    AcousticCharacteristics,
    AcousticComponent,
    ComponentAggregationConfig,
    ComponentConfidence,
    ComponentOccurrence,
    ComponentProvenance,
    PrioritizationWeights,
)
from serein.domain.taxonomy import (
    TAXONOMY_VERSION,
    VALID_CATEGORIES,
    get_taxonomy_snapshot,
    map_label_to_taxonomy,
)


def _ev(
    idx: int,
    class_index: int,
    class_name: str,
    start_s: float,
    end_s: float,
    conf: float = 0.7,
    peak: float | None = None,
    mean: float | None = None,
) -> SoundEvent:
    pk = peak if peak is not None else min(1.0, conf + 0.1)
    mn = mean if mean is not None else max(0.0, conf - 0.1)
    return SoundEvent(
        event_id=f"evt_{idx:04d}",
        class_name=class_name,
        class_index=class_index,
        confidence=conf,
        peak_score=pk,
        mean_score=mn,
        start_s=start_s,
        end_s=end_s,
        duration_seconds=round(end_s - start_s, 3),
        frame_count=max(1, int(round((end_s - start_s) / 0.48))),
        first_frame_index=int(start_s / 0.48),
        last_frame_index=max(int(start_s / 0.48), int(end_s / 0.48)),
    )


def _buf(samples: np.ndarray, sr: int = 44100) -> AudioBuffer:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    return AudioBuffer(arr, sr, infer_channel_layout(int(arr.shape[0])))


# ---------------------------------------------------------------------------
# Stage 1 — Taxonomy (all 521 real AudioSet labels)
# ---------------------------------------------------------------------------


def test_taxonomy_covers_all_521_csv_labels_without_duplicates() -> None:
    csv_path = BACKEND_ROOT / "models" / "yamnet" / "yamnet_class_map.csv"
    snap = get_taxonomy_snapshot()
    assert len(snap) == 521
    assert len({e.class_index for e in snap}) == 521
    assert len({e.class_name for e in snap}) == 521
    assert all(e.category in VALID_CATEGORIES for e in snap)
    assert all(e.taxonomy_version == TAXONOMY_VERSION for e in snap)
    assert all(e.provenance == "explicit_audioset_521" for e in snap)

    if csv_path.is_file():
        rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
        assert len(rows) == 521
        for i, row in enumerate(rows):
            assert snap[i].class_index == int(row["index"])
            assert snap[i].class_name == row["display_name"]

    # Deterministic unknown label fallback
    unk = map_label_to_taxonomy(9999, "Future mystery sound")
    assert unk.category == "other_environmental"
    assert unk.provenance == "unknown_fallback"
    assert unk.class_name == "Future mystery sound"

    # Mismatched index/name falls back safely rather than silently misclassifying
    mismatch = map_label_to_taxonomy(0, "Totally unknown label")
    assert mismatch.category == "other_environmental"
    assert mismatch.provenance == "unknown_fallback"

    # Verify notable overrides
    assert map_label_to_taxonomy(317, "Police car (siren)").category == "alerts_signals"
    assert map_label_to_taxonomy(283, "Rain").category == "weather"
    assert map_label_to_taxonomy(341, "Chainsaw").category == "construction"
    assert map_label_to_taxonomy(87, "Cowbell").category == "music"


def test_taxonomy_strict_index_name_resolution() -> None:
    # Exact index + name
    ok = map_label_to_taxonomy(0, "Speech")
    assert ok.class_index == 0 and ok.category == "human_activity" and ok.provenance == "explicit_audioset_521"

    # Valid index + conflicting name MUST NOT remap via name to index 0
    conflict = map_label_to_taxonomy(1, "Speech")
    assert conflict.class_index == 1
    assert conflict.class_name == "Speech"
    assert conflict.category == "other_environmental"
    assert conflict.provenance == "unknown_fallback"

    # Known name with unknown/out-of-range/negative index -> unknown_fallback
    for bad_idx, expected_idx in [(9999, 9999), (521, 521), (-5, -1)]:
        res = map_label_to_taxonomy(bad_idx, "Speech")
        assert res.class_index == expected_idx
        assert res.class_name == "Speech"
        assert res.category == "other_environmental"
        assert res.provenance == "unknown_fallback"

    # Name-only lookup (class_index is None)
    by_name = map_label_to_taxonomy(None, "Speech")
    assert by_name.class_index == 0 and by_name.provenance == "explicit_audioset_521"

    # Index-only lookup (empty class_name)
    by_idx = map_label_to_taxonomy(1, "   ")
    assert by_idx.class_index == 1 and by_idx.class_name == "Child speech, kid speaking"
    assert by_idx.provenance == "explicit_audioset_521"

    # Strict case sensitivity
    for idx in (0, None):
        wrong_case = map_label_to_taxonomy(idx, "speech")
        assert wrong_case.category == "other_environmental"
        assert wrong_case.provenance == "unknown_fallback"


# ---------------------------------------------------------------------------
# Stage 2 — Domain invariants
# ---------------------------------------------------------------------------


def test_domain_invariants_and_derived_properties() -> None:
    occ1 = ComponentOccurrence(start_s=1.0, end_s=3.0, confidence=0.7, source_event_ids=["evt_0001"])
    occ2 = ComponentOccurrence(start_s=2.5, end_s=5.0, confidence=0.8, source_event_ids=["evt_0002"])
    assert occ1.duration_s == 2.0

    comp = AcousticComponent(
        component_id="cmp_0001",
        recording_id="rec-1",
        job_id="job-1",
        category="transportation",
        label="Car",
        class_index=301,
        source_labels=["Car"],
        confidence=ComponentConfidence(
            peak_score=0.85,
            mean_score=0.65,
            aggregated_score=0.75,
            detection_count=2,
        ),
        occurrences=[occ1, occ2],
        recording_duration_s=10.0,
        temporal_profile="intermittent",
        acoustic_characteristics=AcousticCharacteristics(),
        prioritization=prioritize_component(
            aggregate_events_to_components([_ev(1, 301, "Car", 1.0, 3.0)], recording_duration_s=10.0)[0],
            AcousticCharacteristics(),
        ),
        provenance=ComponentProvenance(model_id="google/yamnet", model_version="v1"),
    )
    # Union active duration of [1,3] U [2.5,5] = 4.0 (NOT 4.5 double counted!)
    assert comp.occurrence_count == 2
    assert comp.first_onset_s == 1.0
    assert comp.last_offset_s == 5.0
    assert comp.span_duration_s == 4.0
    assert comp.active_duration_s == 4.0
    assert comp.relative_activity == pytest.approx(0.4)
    assert comp.confidence.is_calibrated_probability is False
    assert comp.provenance.separation_available is False

    # Round-trip JSON serialization
    raw = comp.model_dump_json()
    reloaded = AcousticComponent.model_validate_json(raw)
    assert reloaded.component_id == "cmp_0001"

    with pytest.raises(ValueError):
        ComponentOccurrence(start_s=2.0, end_s=2.0, confidence=0.5, source_event_ids=["evt_1"])
    with pytest.raises(ValueError):
        ComponentOccurrence(start_s=0.0, end_s=1.0, confidence=1.2, source_event_ids=["evt_1"])
    with pytest.raises(ValueError):
        ComponentOccurrence(start_s=0.0, end_s=1.0, confidence=0.5, source_event_ids=[])
    with pytest.raises(ValueError):
        AcousticCharacteristics(measurement_scope="source_isolated")
    with pytest.raises(ValueError):
        PrioritizationWeights(
            model_confidence=0.0,
            relative_activity=0.0,
            temporal_persistence=0.0,
            continuity=0.0,
            repetition=0.0,
            spectral_concentration=0.0,
        )


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_domain_models_reject_non_finite_floats(bad_val: float) -> None:
    from pydantic import ValidationError

    from serein.domain.components import ComponentListResponse, ComponentPrioritization

    with pytest.raises(ValidationError):
        ComponentOccurrence(start_s=bad_val, end_s=1.0, confidence=0.5, source_event_ids=["e1"])
    with pytest.raises(ValidationError):
        ComponentOccurrence(start_s=0.0, end_s=bad_val, confidence=0.5, source_event_ids=["e1"])
    with pytest.raises(ValidationError):
        ComponentOccurrence(start_s=0.0, end_s=1.0, confidence=bad_val, source_event_ids=["e1"])

    with pytest.raises(ValidationError):
        ComponentConfidence(peak_score=bad_val, mean_score=0.5, aggregated_score=0.5, detection_count=1)
    with pytest.raises(ValidationError):
        ComponentConfidence(peak_score=0.5, mean_score=bad_val, aggregated_score=0.5, detection_count=1)
    with pytest.raises(ValidationError):
        ComponentConfidence(peak_score=0.5, mean_score=0.5, aggregated_score=bad_val, detection_count=1)

    for field in (
        "recording_rms_dbfs",
        "window_rms_linear",
        "window_rms_dbfs",
        "relative_energy_db",
        "spectral_centroid_hz",
        "spectral_bandwidth_hz",
        "spectral_flatness",
        "spectral_rolloff_hz",
        "zero_crossing_rate",
        "temporal_rms_variability_db",
        "temporal_centroid_variability_hz",
    ):
        with pytest.raises(ValidationError):
            AcousticCharacteristics(**{field: bad_val})
    with pytest.raises(ValidationError):
        AcousticCharacteristics(frequency_distribution={"mid": bad_val})

    for wfield in (
        "model_confidence",
        "relative_activity",
        "temporal_persistence",
        "continuity",
        "repetition",
        "spectral_concentration",
    ):
        with pytest.raises(ValidationError):
            PrioritizationWeights(**{wfield: bad_val})

    with pytest.raises(ValidationError):
        ComponentPrioritization(
            priority_score=bad_val,
            factor_scores={},
            factor_weights={},
            factor_contributions={},
            reasons=["r"],
        )
    with pytest.raises(ValidationError):
        ComponentPrioritization(
            priority_score=0.5,
            factor_scores={"model_confidence": bad_val},
            factor_weights={},
            factor_contributions={},
            reasons=["r"],
        )
    with pytest.raises(ValidationError):
        ComponentAggregationConfig(merge_gap_s=bad_val)

    # Also test non-finite JSON token rejection
    json_token = "NaN" if math.isnan(bad_val) else ("Infinity" if bad_val > 0 else "-Infinity")
    with pytest.raises(ValidationError):
        ComponentOccurrence.model_validate_json(
            f'{{"start_s": 0.0, "end_s": 1.0, "confidence": {json_token}, "source_event_ids": ["e1"]}}'
        )
    with pytest.raises(ValidationError):
        AcousticCharacteristics.model_validate_json(
            f'{{"spectral_centroid_hz": {json_token}}}'
        )
    with pytest.raises(ValidationError):
        PrioritizationWeights.model_validate_json(
            f'{{"model_confidence": {json_token}}}'
        )

    # Valid finite boundary values remain accepted
    assert ComponentOccurrence(start_s=0.0, end_s=0.001, confidence=0.0, source_event_ids=["e1"]).confidence == 0.0
    assert ComponentOccurrence(start_s=0.0, end_s=1.0, confidence=1.0, source_event_ids=["e1"]).confidence == 1.0


def test_aggregation_deduplicates_identical_and_rejects_conflicting_event_ids() -> None:
    e1 = _ev(1, 301, "Car", 1.0, 2.5, conf=0.7)
    e1_copy = e1.model_copy(deep=True)
    e2 = _ev(2, 301, "Car", 4.0, 5.5, conf=0.6)

    # Identical duplicates in different orders produce identical deduplicated result
    c_fwd = aggregate_events_to_components([e1, e1_copy, e2], recording_duration_s=10.0)
    c_rev = aggregate_events_to_components([e2, e1_copy, e1], recording_duration_s=10.0)
    assert c_fwd[0].confidence.detection_count == 2
    assert c_fwd[0].occurrences[0].source_event_ids == ["evt_0001"]
    assert c_fwd[0].occurrences[1].source_event_ids == ["evt_0002"]
    assert c_fwd == c_rev

    # Conflicting duplicate with same event_id raises ValueError
    e1_conflict = e1.model_copy(update={"confidence": 0.9})
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        aggregate_events_to_components([e1, e1_conflict], recording_duration_s=10.0)

    # Conflicting duplicate caught even when one copy falls below min_confidence
    e1_low = e1.model_copy(update={"confidence": 0.01})
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        aggregate_events_to_components(
            [e1, e1_low],
            recording_duration_s=10.0,
            config=ComponentAggregationConfig(min_confidence=0.2),
        )

    # Empty event_id rejected explicitly
    e_empty = e1.model_copy(update={"event_id": "   "})
    with pytest.raises(ValueError, match="event_id"):
        aggregate_events_to_components([e_empty], recording_duration_s=10.0)


# ---------------------------------------------------------------------------
# Stage 3 — Temporal aggregation
# ---------------------------------------------------------------------------


def test_aggregation_preserves_distinct_labels_and_profiles() -> None:
    events = [
        _ev(1, 407, "Air conditioning", 0.0, 8.5, conf=0.8),  # continuous
        _ev(2, 301, "Car", 1.0, 2.2, conf=0.6),
        _ev(3, 301, "Car", 2.5, 4.0, conf=0.65),  # small gap 0.3 <= 0.5 -> consolidates
        _ev(4, 301, "Car", 7.0, 8.2, conf=0.7),  # large gap 3.0 > 0.5 -> separate occurrence
        _ev(5, 310, "Truck", 1.1, 2.4, conf=0.7),  # same category, DIFFERENT class -> MUST stay separate!
        _ev(6, 302, "Vehicle horn, car horn, honking", 3.0, 3.6, conf=0.9),  # transient
        _ev(7, 9999, "Alien sound", 4.0, 4.8, conf=0.5),  # unknown fallback
        _ev(8, 0, "Speech", 5.0, 6.0, conf=0.05),  # filtered by min_confidence=0.15
    ]
    cands = aggregate_events_to_components(events, recording_duration_s=10.0)
    by_label = {c.label: c for c in cands}

    assert set(by_label.keys()) == {
        "Air conditioning",
        "Car",
        "Truck",
        "Vehicle horn, car horn, honking",
        "Alien sound",
    }
    assert by_label["Air conditioning"].temporal_profile == "continuous"
    assert by_label["Car"].temporal_profile == "intermittent"
    assert len(by_label["Car"].occurrences) == 2
    assert by_label["Car"].occurrences[0].source_event_ids == ["evt_0002", "evt_0003"]
    assert by_label["Car"].occurrences[1].source_event_ids == ["evt_0004"]
    assert by_label["Truck"].category == "transportation"
    assert by_label["Vehicle horn, car horn, honking"].temporal_profile == "transient"
    assert by_label["Alien sound"].category == "other_environmental"
    assert by_label["Alien sound"].taxonomy_provenance == "unknown_fallback"
    assert [c.component_id for c in cands] == [f"cmp_{i:04d}" for i in range(1, len(cands) + 1)]

    # Deterministic repeatability
    cands2 = aggregate_events_to_components(list(reversed(events)), recording_duration_s=10.0)
    assert [(c.component_id, c.label, c.temporal_profile) for c in cands] == [
        (c.component_id, c.label, c.temporal_profile) for c in cands2
    ]
    assert aggregate_events_to_components([], recording_duration_s=10.0) == []


def test_aggregation_dense_1000_events_performance() -> None:
    dense = [
        _ev(i, i % 20, f"Class_{i % 20}", (i % 100) * 0.5, (i % 100) * 0.5 + 0.4, conf=0.5)
        for i in range(1000)
    ]
    t0 = time.perf_counter()
    cands = aggregate_events_to_components(dense, recording_duration_s=60.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(cands) == 20
    assert elapsed_ms < 500.0


# ---------------------------------------------------------------------------
# Stage 4 — Time-window acoustic characterization
# ---------------------------------------------------------------------------


def test_characterizer_dsp_signals_and_stereo() -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr

    # 1. Pure silence -> undefined spectral metrics stay None (never misleading 0.0)
    sil = characterize_intervals_from_buffer(_buf(np.zeros(sr * 2, dtype=np.float32), sr), [(0.0, 2.0)])
    assert sil.measurement_scope == "time_window_mixture"
    assert sil.window_rms_dbfs is None
    assert sil.spectral_centroid_hz is None
    assert sil.spectral_flatness is None
    assert sil.temporal_rms_variability_db is None

    # 2. Pure 1 kHz sine vs white noise
    sine = (0.5 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    rng = np.random.default_rng(42)
    wn = np.clip(rng.normal(0.0, 0.2, size=sr * 2), -1.0, 1.0).astype(np.float32)
    cs = characterize_intervals_from_buffer(_buf(sine, sr), [(0.0, 2.0)])
    cw = characterize_intervals_from_buffer(_buf(wn, sr), [(0.0, 2.0)])
    assert cs.spectral_centroid_hz == pytest.approx(1000.0, abs=40.0)
    assert cs.spectral_flatness is not None and cs.spectral_flatness < 0.05
    assert cw.spectral_flatness is not None and cw.spectral_flatness > 0.45
    assert cw.spectral_centroid_hz is not None and cw.spectral_centroid_hz > 9000.0

    # 3. Frequency sweep has high centroid variability
    sweep = (0.4 * np.sin(2.0 * np.pi * (200.0 * t + 1000.0 * t * t))).astype(np.float32)
    csw = characterize_intervals_from_buffer(_buf(sweep, sr), [(0.0, 2.0)])
    assert (csw.temporal_centroid_variability_hz or 0.0) > 500.0

    # 4. Anti-phase stereo never cancels to false silence
    anti = np.stack([sine, -sine], axis=0)
    ca = characterize_intervals_from_buffer(_buf(anti, sr), [(0.0, 2.0)])
    assert ca.channel_policy == "stereo_incoherent_power_average"
    assert ca.window_rms_dbfs == pytest.approx(cs.window_rms_dbfs, abs=0.05)
    assert ca.spectral_centroid_hz == pytest.approx(cs.spectral_centroid_hz, abs=1.0)

    # 5. Window selection isolates active region from silent tail
    mix = np.zeros(sr * 2, dtype=np.float32)
    mix[:sr] = sine[:sr]
    cm = characterize_intervals_from_buffer(_buf(mix, sr), [(0.0, 1.0)])
    assert cm.relative_energy_db is not None and cm.relative_energy_db == pytest.approx(3.01, abs=0.2)

    # 6. Multi-sample-rate check (16k, 48k)
    for test_sr in (16000, 48000):
        tt = np.arange(test_sr, dtype=np.float64) / test_sr
        tone = (0.4 * np.sin(2.0 * np.pi * 1000.0 * tt)).astype(np.float32)
        cr = characterize_intervals_from_buffer(_buf(tone, test_sr), [(0.0, 1.0)])
        assert cr.spectral_centroid_hz == pytest.approx(1000.0, abs=40.0)
        assert math.isfinite(cr.window_rms_dbfs or 0.0)


# ---------------------------------------------------------------------------
# Stage 5 — Explainable prioritization (category-neutral)
# ---------------------------------------------------------------------------


def test_prioritizer_explainable_category_neutral_and_missing_factor() -> None:
    car = aggregate_events_to_components([_ev(1, 301, "Car", 0.0, 4.0, conf=0.7)], recording_duration_s=10.0)[0]
    bird = aggregate_events_to_components([_ev(1, 106, "Bird", 0.0, 4.0, conf=0.7)], recording_duration_s=10.0)[0]
    chars = AcousticCharacteristics(spectral_flatness=0.2)

    p_car = prioritize_component(car, chars)
    p_bird = prioritize_component(bird, chars)
    # Identical evidence -> identical priority regardless of category!
    assert p_car.priority_score == p_bird.priority_score
    assert sum(p_car.factor_contributions.values()) == pytest.approx(p_car.priority_score, abs=0.005)
    assert sum(p_car.factor_weights.values()) == pytest.approx(1.0, abs=1e-4)
    assert len(p_car.reasons) >= 1
    assert "annoy" not in p_car.interpretation.lower() or "does not" in p_car.interpretation.lower()

    # Missing spectral flatness cleanly renormalizes active weights to 1.0
    p_missing = prioritize_component(car, AcousticCharacteristics(spectral_flatness=None))
    assert p_missing.factor_weights["spectral_concentration"] == 0.0
    assert sum(p_missing.factor_weights.values()) == pytest.approx(1.0, abs=1e-4)
