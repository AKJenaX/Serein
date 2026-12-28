import math
import time
from pathlib import Path

import numpy as np
import pytest

from serein.audio.engines.events_yamnet import (
    YAMNET_NUM_CLASSES,
    YAMNET_SAMPLE_RATE_HZ,
    YAMNET_WINDOW_SAMPLES,
    LiteRTYamnetRuntime,
    YamnetSoundEventEngine,
    load_yamnet_labels,
    preprocess_for_yamnet,
    slice_yamnet_frames,
)
from serein.audio.events.segmentation import segment_frame_predictions, smooth_frame_scores
from serein.core.config import BACKEND_ROOT
from serein.core.exceptions import AnalysisError, ModelUnavailableError
from serein.domain.analysis import EventDetectionConfig
from serein.domain.audio import AudioBuffer


class FakeFrameRuntime:
    runtime_name = "mock-frame-runtime"
    input_length = YAMNET_WINDOW_SAMPLES
    num_classes = YAMNET_NUM_CLASSES

    def __init__(self, script: list[dict[int, float]]) -> None:
        self._script = script
        self.calls: list[np.ndarray] = []
        self.closed = False

    def predict_frame(self, waveform_1d_f32: np.ndarray) -> np.ndarray:
        idx = len(self.calls)
        self.calls.append(waveform_1d_f32.copy())
        row = np.zeros(self.num_classes, dtype=np.float32)
        if idx < len(self._script):
            for cls_idx, score in self._script[idx].items():
                row[cls_idx] = score
        return row

    def close(self) -> None:
        self.closed = True


def _labels() -> list[str]:
    names = [f"Class_{i}" for i in range(YAMNET_NUM_CLASSES)]
    names[0] = "Speech"
    names[300] = "Vehicle"
    names[308] = "Vehicle horn, car horn, honking"
    return names


# ---------------------------------------------------------------------------
# Temporal segmentation unit tests
# ---------------------------------------------------------------------------


def test_segment_single_continuous_and_boundary_clamping() -> None:
    scores = np.zeros((6, YAMNET_NUM_CLASSES), dtype=np.float32)
    scores[:, 300] = 0.8
    cfg = EventDetectionConfig(threshold=0.25, release_threshold=0.15, smoothing_window_frames=1)
    events, top = segment_frame_predictions(
        frame_scores=scores,
        class_labels=_labels(),
        hop_seconds=0.48,
        window_seconds=0.975,
        audio_duration_seconds=3.0,
        config=cfg,
    )
    assert len(events) == 1
    ev = events[0]
    assert ev.class_name == "Vehicle"
    assert ev.start_s == 0.0
    assert ev.end_s == pytest.approx(3.0, abs=0.001)
    assert ev.confidence == pytest.approx(0.8, abs=1e-4)
    assert top[0].class_name == "Vehicle"
    assert top[0].event_count == 1


def test_segment_hysteresis_gap_merge_and_split() -> None:
    scores = np.zeros((10, YAMNET_NUM_CLASSES), dtype=np.float32)
    # Burst 1: frames 0-1 active; frame 2 stays above release (0.18 > 0.15)
    scores[0, 308] = 0.70
    scores[1, 308] = 0.60
    scores[2, 308] = 0.18
    # Drop below release at frame 3; Burst 2 at frame 4 (small gap -> merges)
    scores[3, 308] = 0.05
    scores[4, 308] = 0.55
    # Large gap at frames 5-7; Burst 3 at frame 8-9 (separate event)
    scores[8, 308] = 0.85
    scores[9, 308] = 0.75

    cfg = EventDetectionConfig(
        threshold=0.30,
        release_threshold=0.15,
        merge_gap_s=0.25,
        min_duration_s=0.25,
        smoothing_window_frames=1,
    )
    events, _ = segment_frame_predictions(
        frame_scores=scores,
        class_labels=_labels(),
        hop_seconds=0.5,
        window_seconds=0.5,  # Non-overlapping windows to isolate gap merging vs splitting
        audio_duration_seconds=5.0,
        config=cfg,
    )
    # Burst 1 (0..1.5) and Burst 2 (2.0..2.5) have 0.5s gap > 0.25 -> separate; Burst 3 (4.0..5.0) separate
    assert len(events) == 3

    cfg_merge = cfg.model_copy(update={"merge_gap_s": 0.6})
    merged_events, _ = segment_frame_predictions(
        frame_scores=scores,
        class_labels=_labels(),
        hop_seconds=0.5,
        window_seconds=0.5,
        audio_duration_seconds=5.0,
        config=cfg_merge,
    )
    assert len(merged_events) == 2
    assert merged_events[0].start_s == 0.0
    assert merged_events[0].end_s == 2.5
    assert merged_events[1].start_s == 4.0


def test_segment_overlapping_classes_and_min_duration_filter() -> None:
    scores = np.zeros((5, YAMNET_NUM_CLASSES), dtype=np.float32)
    scores[0:4, 0] = 0.7  # Speech
    scores[1:3, 308] = 0.9  # Overlapping horn
    scores[4, 300] = 0.6  # Short tail event
    scores[0:5, 10] = 0.1  # Always below threshold

    cfg = EventDetectionConfig(
        threshold=0.3,
        release_threshold=0.15,
        min_duration_s=0.6,
        smoothing_window_frames=1,
    )
    events, top = segment_frame_predictions(
        frame_scores=scores,
        class_labels=_labels(),
        hop_seconds=0.5,
        window_seconds=0.5,
        audio_duration_seconds=2.5,
        config=cfg,
    )
    names = {e.class_name for e in events}
    assert names == {"Speech", "Vehicle horn, car horn, honking"}
    assert "Vehicle" not in names  # filtered out by min_duration_s (0.5 < 0.6)
    assert all(tc.class_name != "Class_10" for tc in top if tc.event_count > 0)


def test_segment_smoothing_and_very_short_recording() -> None:
    raw = np.array([[0.0], [1.0], [0.0]], dtype=np.float32)
    smoothed = smooth_frame_scores(raw, 3)
    assert smoothed.shape == raw.shape
    assert smoothed[1, 0] == pytest.approx(1.0 / 3.0, abs=1e-5)

    single = np.zeros((1, YAMNET_NUM_CLASSES), dtype=np.float32)
    single[0, 308] = 0.8
    events, _ = segment_frame_predictions(
        frame_scores=single,
        class_labels=_labels(),
        hop_seconds=0.48,
        window_seconds=0.975,
        audio_duration_seconds=0.3,
        config=EventDetectionConfig(threshold=0.3, min_duration_s=0.1),
    )
    assert len(events) == 1
    assert events[0].start_s == 0.0
    assert events[0].end_s == 0.3


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_segment_rejects_non_finite_scores(bad_val: float) -> None:
    scores = np.zeros((3, YAMNET_NUM_CLASSES), dtype=np.float32)
    scores[1, 300] = bad_val
    with pytest.raises(ValueError, match="non-finite"):
        segment_frame_predictions(
            frame_scores=scores,
            class_labels=_labels(),
            hop_seconds=0.48,
            window_seconds=0.975,
            audio_duration_seconds=2.0,
            config=EventDetectionConfig(threshold=0.25, smoothing_window_frames=1),
        )


def test_segment_zero_merge_gap_does_not_bridge_inactive_frame() -> None:
    scores = np.zeros((3, YAMNET_NUM_CLASSES), dtype=np.float32)
    scores[0, 308] = 0.85
    scores[1, 308] = 0.0  # Inactive frame between two active frames with overlapping windows
    scores[2, 308] = 0.85
    events, _ = segment_frame_predictions(
        frame_scores=scores,
        class_labels=_labels(),
        hop_seconds=0.48,
        window_seconds=0.975,
        audio_duration_seconds=2.5,
        config=EventDetectionConfig(threshold=0.3, merge_gap_s=0.0, smoothing_window_frames=1),
    )
    assert len(events) == 2
    assert events[0].event_id == "evt_0001"
    assert events[1].event_id == "evt_0002"
    assert events[0].first_frame_index == 0 and events[0].last_frame_index == 0
    assert events[1].first_frame_index == 2 and events[1].last_frame_index == 2


def test_event_config_rejects_invalid_params_and_sorts_ids() -> None:
    with pytest.raises(ValueError, match="release_threshold"):
        EventDetectionConfig(threshold=0.3, release_threshold=0.5)
    with pytest.raises(ValueError, match="odd"):
        EventDetectionConfig(smoothing_window_frames=4)
    # Dynamic default release_threshold handles low threshold without failure
    low_cfg = EventDetectionConfig(threshold=0.1)
    assert low_cfg.resolved_release_threshold == pytest.approx(0.06)

    # Post-sort event IDs follow chronological order even when earlier class index starts later
    scores = np.zeros((4, YAMNET_NUM_CLASSES), dtype=np.float32)
    scores[2:4, 0] = 0.8  # Speech starts later
    scores[0:2, 308] = 0.9  # Horn starts earlier
    events, _ = segment_frame_predictions(
        frame_scores=scores,
        class_labels=_labels(),
        hop_seconds=0.5,
        window_seconds=0.5,
        audio_duration_seconds=2.0,
        config=EventDetectionConfig(threshold=0.3, smoothing_window_frames=1),
    )
    assert [e.event_id for e in events] == ["evt_0001", "evt_0002"]
    assert events[0].start_s < events[1].start_s


def test_yamnet_runtime_nan_wrapped_as_analysis_error() -> None:
    fake = FakeFrameRuntime([{0: float("nan")}])
    engine = YamnetSoundEventEngine(runtime=fake, labels=_labels(), enabled=True)
    buf = AudioBuffer(samples=np.zeros((1, 16000), dtype=np.float32), sample_rate_hz=16000, channel_layout="mono")
    with pytest.raises(AnalysisError) as exc_info:
        engine.detect_buffer(buf, "rec-nan")
    assert exc_info.value.code == "INVALID_MODEL_OUTPUT"


# ---------------------------------------------------------------------------
# YAMNet preprocessing & mocked adapter unit tests
# ---------------------------------------------------------------------------


def test_preprocess_and_framing_for_yamnet() -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float32) / sr
    stereo = np.stack([0.8 * np.sin(2.0 * np.pi * 440.0 * t), 0.2 * np.sin(2.0 * np.pi * 440.0 * t)], axis=0)
    buf = AudioBuffer(samples=stereo, sample_rate_hz=sr, channel_layout="stereo")

    mono_16k, info = preprocess_for_yamnet(buf)
    assert info["source_sample_rate_hz"] == 44100
    assert info["target_sample_rate_hz"] == YAMNET_SAMPLE_RATE_HZ
    assert info["downmixed_to_mono"] is True
    assert info["resampled"] is True
    assert mono_16k.dtype == np.float32
    assert abs(mono_16k.size - 32000) <= 10
    assert float(np.max(np.abs(mono_16k))) <= 1.0

    frames = slice_yamnet_frames(mono_16k, hop_samples=7680)
    assert frames.ndim == 2 and frames.shape[1] == YAMNET_WINDOW_SAMPLES
    assert frames.dtype == np.float32

    exact = slice_yamnet_frames(np.ones(YAMNET_WINDOW_SAMPLES, dtype=np.float32), hop_samples=7680)
    assert exact.shape == (1, YAMNET_WINDOW_SAMPLES)

    with pytest.raises(AnalysisError):
        preprocess_for_yamnet(
            AudioBuffer(
                samples=np.zeros((1, 0), dtype=np.float32),
                sample_rate_hz=16000,
                channel_layout="mono",
            )
        )


def test_yamnet_adapter_mocked_runtime_and_close() -> None:
    fake = FakeFrameRuntime(
        [
            {0: 0.8, 300: 0.5},
            {0: 0.75, 300: 0.6, 308: 0.9},
            {300: 0.55, 308: 0.85},
            {300: 0.4},
        ]
    )
    engine = YamnetSoundEventEngine(runtime=fake, labels=_labels(), enabled=True)
    assert engine.get_status()["available"] is True

    buf = AudioBuffer(samples=np.zeros((1, 32000), dtype=np.float32), sample_rate_hz=16000, channel_layout="mono")
    res = engine.detect_buffer(
        buf,
        "rec-mock",
        EventDetectionConfig(threshold=0.3, release_threshold=0.15, smoothing_window_frames=1),
    )
    assert res.status == "ready"
    assert res.model_id == "google/yamnet"
    assert res.prediction_granularity == "frame"
    assert "uncalibrated" in res.disclaimer.lower()
    assert len(fake.calls) == res.frame_count
    assert {"Speech", "Vehicle", "Vehicle horn, car horn, honking"} == {e.class_name for e in res.events}

    engine.close()
    assert fake.closed is True


def test_yamnet_unavailable_states_do_not_leak_full_path(tmp_path: Path) -> None:
    missing = tmp_path / "secret_dir" / "missing_yamnet.tflite"
    engine_missing = YamnetSoundEventEngine(model_path=missing, enabled=True)
    status = engine_missing.get_status()
    assert status["available"] is False
    assert "secret_dir" not in str(status)

    buf = AudioBuffer(samples=np.zeros((1, 16000), dtype=np.float32), sample_rate_hz=16000, channel_layout="mono")
    with pytest.raises(ModelUnavailableError) as exc_info:
        engine_missing.detect_buffer(buf, "rec-missing")
    assert "secret_dir" not in exc_info.value.message
    assert "secret_dir" not in str(exc_info.value.details)

    engine_disabled = YamnetSoundEventEngine(enabled=False)
    assert engine_disabled.get_status()["available"] is False
    with pytest.raises(ModelUnavailableError):
        engine_disabled.detect_buffer(buf, "rec-disabled")


# ---------------------------------------------------------------------------
# REAL YAMNet CPU integration test (uses actual backend/models/yamnet/yamnet.tflite)
# ---------------------------------------------------------------------------

MODEL_PATH = BACKEND_ROOT / "models" / "yamnet" / "yamnet.tflite"
CLASS_MAP_PATH = BACKEND_ROOT / "models" / "yamnet" / "yamnet_class_map.csv"


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Real yamnet.tflite artifact not installed locally.")
def test_real_yamnet_cpu_inference_and_label_alignment() -> None:
    csv_labels = load_yamnet_labels(CLASS_MAP_PATH, None)
    emb_labels = load_yamnet_labels(None, MODEL_PATH)
    assert len(csv_labels) == YAMNET_NUM_CLASSES
    assert csv_labels == emb_labels

    engine = YamnetSoundEventEngine(
        model_path=MODEL_PATH,
        class_map_path=CLASS_MAP_PATH,
        enabled=True,
    )
    try:
        sr = 44100
        duration_s = 3.0
        t = np.arange(int(sr * duration_s), dtype=np.float64) / sr
        # Synthetic dual-tone + silence mix (deterministic real audio waveform)
        wave = np.zeros(t.size, dtype=np.float32)
        active = t < 2.0
        wave[active] = (
            0.5 * np.sin(2.0 * np.pi * 440.0 * t[active])
            + 0.25 * np.sin(2.0 * np.pi * 880.0 * t[active])
        ).astype(np.float32)
        buf = AudioBuffer(samples=wave[np.newaxis, :], sample_rate_hz=sr, channel_layout="mono")

        t0 = time.perf_counter()
        result = engine.detect_buffer(
            buf,
            "rec-real-yamnet",
            EventDetectionConfig(threshold=0.15, release_threshold=0.08, min_duration_s=0.25),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert result.status == "ready"
        assert result.metadata.runtime == "ai-edge-litert-cpu"
        assert result.frame_count >= 5
        assert len(result.top_classes) >= 1
        for tc in result.top_classes:
            assert math.isfinite(tc.max_score)
            assert 0.0 <= tc.max_score <= 1.0
        for ev in result.events:
            assert 0.0 <= ev.confidence <= 1.0
            assert 0.0 <= ev.start_s < ev.end_s <= duration_s + 0.001
        assert elapsed_ms < 10000.0
    finally:
        engine.close()


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Real yamnet.tflite artifact not installed locally.")
def test_real_yamnet_sha256_verification_and_runtime_closed_error() -> None:
    official_sha = "4D8B4A53282DC83EF04E3E7DBC4FBC98082E34E44ED798E16C3A0CDD4C584FAF"
    ok_engine = YamnetSoundEventEngine(
        model_path=MODEL_PATH,
        class_map_path=CLASS_MAP_PATH,
        expected_sha256=official_sha,
    )
    assert ok_engine.get_status()["available"] is True

    bad_engine = YamnetSoundEventEngine(
        model_path=MODEL_PATH,
        class_map_path=CLASS_MAP_PATH,
        expected_sha256="0" * 64,
    )
    status = bad_engine.get_status()
    assert status["available"] is False
    assert "integrity" in status["reason"].lower()

    buf = AudioBuffer(
        samples=np.zeros((1, 16000), dtype=np.float32),
        sample_rate_hz=16000,
        channel_layout="mono",
    )
    with pytest.raises(ModelUnavailableError) as exc_info:
        bad_engine.detect_buffer(buf, "rec-bad-sha")
    assert exc_info.value.code == "MODEL_INTEGRITY_ERROR"
    assert str(MODEL_PATH.parent) not in exc_info.value.message

    # Calling LiteRTYamnetRuntime.predict_frame() directly after close() raises clean AnalysisError
    rt = LiteRTYamnetRuntime(MODEL_PATH)
    rt.close()
    with pytest.raises(AnalysisError) as closed_exc:
        rt.predict_frame(np.zeros(YAMNET_WINDOW_SAMPLES, dtype=np.float32))
    assert closed_exc.value.code == "RUNTIME_CLOSED"
