import csv
import hashlib
import logging
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import soxr

from serein.audio.engines.base import EventDetectionOptions, SoundEventResult, SoundEventSegment
from serein.audio.events.segmentation import segment_frame_predictions
from serein.audio.io import load_audio_ref
from serein.core.exceptions import AnalysisError, ModelUnavailableError
from serein.domain.analysis import (
    AnalysisMetadata,
    EventDetectionConfig,
    EventDetectionResult,
)
from serein.domain.audio import AudioBuffer, AudioRef
from serein.storage.base import StorageBackend

logger = logging.getLogger(__name__)

YAMNET_MODEL_ID = "google/yamnet"
YAMNET_MODEL_VERSION = "mediapipe-float32-v1"
YAMNET_SAMPLE_RATE_HZ = 16000
YAMNET_WINDOW_SAMPLES = 15600  # 0.975 s @ 16 kHz (verified from tensor shape)
YAMNET_NUM_CLASSES = 521


class FrameClassifierRuntime(Protocol):
    """Lightweight runtime abstraction decoupling YAMNet adapter from LiteRT."""

    runtime_name: str
    input_length: int
    num_classes: int

    def predict_frame(self, waveform_1d_f32: np.ndarray) -> np.ndarray: ...

    def close(self) -> None: ...


def load_yamnet_labels(class_map_path: Path | None, model_path: Path | None = None) -> list[str]:
    """Load 521 AudioSet labels from official CSV or embedded TFLite task metadata."""
    if class_map_path is not None and class_map_path.is_file():
        labels: list[str] = []
        with class_map_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                display_name = (row.get("display_name") or "").strip()
                if display_name:
                    labels.append(display_name)
        if len(labels) == YAMNET_NUM_CLASSES:
            return labels
        raise AnalysisError(
            f"YAMNet class map at '{class_map_path}' contained {len(labels)} labels; expected {YAMNET_NUM_CLASSES}.",
            code="INVALID_CLASS_MAP",
        )

    if model_path is not None and model_path.is_file() and zipfile.is_zipfile(model_path):
        with zipfile.ZipFile(model_path) as zf:
            if "yamnet_label_list.txt" in zf.namelist():
                raw = zf.read("yamnet_label_list.txt").decode("utf-8").splitlines()
                labels = [line.strip() for line in raw if line.strip()]
                if len(labels) == YAMNET_NUM_CLASSES:
                    return labels

    raise ModelUnavailableError(
        "YAMNet class label map was not found. Provide yamnet_class_map.csv or the official "
        "MediaPipe yamnet.tflite bundle containing embedded metadata.",
        code="MODEL_UNAVAILABLE",
    )


def preprocess_for_yamnet(buffer: AudioBuffer) -> tuple[np.ndarray, dict[str, Any]]:
    """Convert AudioBuffer (channels, frames) to mono 16 kHz float32 waveform in [-1, 1]."""
    if buffer.frame_count <= 0:
        raise AnalysisError("Cannot run YAMNet preprocessing on an empty buffer.", code="EMPTY_AUDIO")
    if not np.isfinite(buffer.samples).all():
        raise AnalysisError("Cannot run YAMNet on audio containing NaN/Inf.", code="NON_FINITE_AUDIO")

    if buffer.channels == 2:
        mono = np.mean(buffer.samples, axis=0, dtype=np.float32)
        downmixed = True
    else:
        mono = buffer.samples[0].astype(np.float32, copy=False)
        downmixed = False

    if buffer.sample_rate_hz != YAMNET_SAMPLE_RATE_HZ:
        mono_16k = soxr.resample(mono, buffer.sample_rate_hz, YAMNET_SAMPLE_RATE_HZ, quality="HQ")
        mono_16k = np.asarray(mono_16k, dtype=np.float32)
        resampled = True
    else:
        mono_16k = np.ascontiguousarray(mono, dtype=np.float32)
        resampled = False

    mono_16k = np.clip(mono_16k, -1.0, 1.0)
    info = {
        "source_sample_rate_hz": buffer.sample_rate_hz,
        "target_sample_rate_hz": YAMNET_SAMPLE_RATE_HZ,
        "source_channels": buffer.channels,
        "downmixed_to_mono": downmixed,
        "resampled": resampled,
        "resampled_samples": int(mono_16k.size),
    }
    return mono_16k, info


def slice_yamnet_frames(waveform_16k: np.ndarray, hop_samples: int, window_samples: int = YAMNET_WINDOW_SAMPLES) -> np.ndarray:
    """Slice mono 16 kHz audio into fixed-length [window_samples] frames (zero-padding tail)."""
    if hop_samples <= 0:
        raise AnalysisError("hop_samples must be positive.")
    total = waveform_16k.size
    if total == 0:
        raise AnalysisError("Empty waveform cannot be framed for YAMNet.")

    if total <= window_samples:
        frame = np.zeros(window_samples, dtype=np.float32)
        frame[:total] = waveform_16k
        return frame[np.newaxis, :]

    frames: list[np.ndarray] = []
    start = 0
    while start < total:
        end = start + window_samples
        if end <= total:
            frames.append(waveform_16k[start:end])
        else:
            tail = np.zeros(window_samples, dtype=np.float32)
            tail[: total - start] = waveform_16k[start:total]
            frames.append(tail)
            break
        if end == total:
            break
        start += hop_samples

    return np.ascontiguousarray(np.stack(frames, axis=0), dtype=np.float32)


class LiteRTYamnetRuntime:
    """CPU inference wrapper over ai_edge_litert validating YAMNet's exact tensor contract."""

    runtime_name = "ai-edge-litert-cpu"

    def __init__(self, model_path: Path) -> None:
        if not model_path.is_file():
            raise ModelUnavailableError(
                f"YAMNet model file '{model_path.name}' was not found. Download the official Google "
                "MediaPipe float32/1/yamnet.tflite artifact (see docs/phase-2b-acoustic-intelligence.md).",
                code="MODEL_UNAVAILABLE",
                details={"model_filename": model_path.name},
            )
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError as exc:
            raise ModelUnavailableError(
                "ai-edge-litert runtime is not installed in the backend environment.",
                code="MODEL_RUNTIME_UNAVAILABLE",
            ) from exc

        self._lock = threading.Lock()
        self._interpreter = Interpreter(model_path=str(model_path))
        self._interpreter.allocate_tensors()

        inputs = self._interpreter.get_input_details()
        outputs = self._interpreter.get_output_details()
        if not inputs or not outputs:
            raise AnalysisError("YAMNet model missing expected input/output tensors.")

        in_info = inputs[0]
        out_info = outputs[0]
        in_shape = tuple(int(x) for x in in_info["shape"])
        out_shape = tuple(int(x) for x in out_info["shape"])

        if in_shape != (YAMNET_WINDOW_SAMPLES,) or in_info["dtype"] != np.float32:
            raise AnalysisError(
                f"Unexpected YAMNet input tensor spec: shape={in_shape}, dtype={in_info['dtype']}; "
                f"expected ({YAMNET_WINDOW_SAMPLES},) float32.",
                code="MODEL_TENSOR_MISMATCH",
            )
        if out_shape != (1, YAMNET_NUM_CLASSES) or out_info["dtype"] != np.float32:
            raise AnalysisError(
                f"Unexpected YAMNet output tensor spec: shape={out_shape}, dtype={out_info['dtype']}; "
                f"expected (1, {YAMNET_NUM_CLASSES}) float32.",
                code="MODEL_TENSOR_MISMATCH",
            )

        self._input_index = int(in_info["index"])
        self._output_index = int(out_info["index"])
        self.input_length = YAMNET_WINDOW_SAMPLES
        self.num_classes = YAMNET_NUM_CLASSES

    def predict_frame(self, waveform_1d_f32: np.ndarray) -> np.ndarray:
        if waveform_1d_f32.shape != (self.input_length,) or waveform_1d_f32.dtype != np.float32:
            raise AnalysisError(
                f"YAMNet frame must be shape ({self.input_length},) float32, got "
                f"{waveform_1d_f32.shape} {waveform_1d_f32.dtype}."
            )
        with self._lock:
            if self._interpreter is None:
                raise AnalysisError(
                    "LiteRTYamnetRuntime has been closed and cannot run inference.",
                    code="RUNTIME_CLOSED",
                )
            self._interpreter.set_tensor(self._input_index, waveform_1d_f32)
            self._interpreter.invoke()
            scores = self._interpreter.get_tensor(self._output_index)
        return np.asarray(scores[0], dtype=np.float32).copy()

    def close(self) -> None:
        with self._lock:
            self._interpreter = None  # type: ignore[assignment]


class YamnetSoundEventEngine:
    """SoundEventEngine adapter powered by Google YAMNet (lazy-loaded, CPU-friendly)."""

    def __init__(
        self,
        *,
        storage: StorageBackend | None = None,
        model_path: Path | None = None,
        class_map_path: Path | None = None,
        expected_sha256: str | None = None,
        enabled: bool = True,
        runtime: FrameClassifierRuntime | None = None,
        labels: list[str] | None = None,
    ) -> None:
        self._storage = storage
        self._model_path = model_path
        self._class_map_path = class_map_path
        self._expected_sha256 = expected_sha256.strip().upper() if expected_sha256 else None
        self._enabled = enabled
        self._runtime = runtime
        self._labels = labels
        self._init_lock = threading.Lock()
        self._model_sha256: str | None = None
        self._sha_cache: tuple[int, int, str] | None = None

    def _compute_sha256(self, model_path: Path) -> str:
        stat = model_path.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        if self._sha_cache is not None and self._sha_cache[:2] == key:
            return self._sha_cache[2]
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest().upper()
        self._sha_cache = (key[0], key[1], digest)
        return digest

    def _verify_model_integrity(self, model_path: Path) -> str:
        actual = self._compute_sha256(model_path)
        if self._expected_sha256 is not None and actual != self._expected_sha256:
            logger.warning(
                "YAMNet SHA-256 mismatch for %s (expected=%s..., actual=%s...)",
                model_path.name,
                self._expected_sha256[:12],
                actual[:12],
            )
            raise ModelUnavailableError(
                f"YAMNet model artifact '{model_path.name}' failed SHA-256 integrity verification.",
                code="MODEL_INTEGRITY_ERROR",
                status_code=503,
                details={"model_filename": model_path.name},
            )
        return actual

    def get_status(self) -> dict[str, Any]:
        if not self._enabled:
            return {"available": False, "reason": "YAMNet disabled via SEREIN_YAMNET_ENABLED=false."}
        if self._runtime is not None and self._labels is not None:
            return {"available": True, "runtime": self._runtime.runtime_name, "model_id": YAMNET_MODEL_ID}
        if self._model_path is None or not self._model_path.is_file():
            hint = self._model_path.name if self._model_path is not None else "yamnet.tflite"
            return {
                "available": False,
                "reason": f"Model artifact '{hint}' is not installed.",
                "model_id": YAMNET_MODEL_ID,
            }
        if self._expected_sha256 is not None:
            try:
                self._verify_model_integrity(self._model_path)
            except ModelUnavailableError as exc:
                return {
                    "available": False,
                    "reason": exc.message,
                    "model_id": YAMNET_MODEL_ID,
                }
        return {
            "available": True,
            "runtime": "ai-edge-litert-cpu",
            "model_id": YAMNET_MODEL_ID,
            "model_filename": self._model_path.name,
        }

    def _ensure_loaded(self) -> tuple[FrameClassifierRuntime, list[str]]:
        if not self._enabled:
            raise ModelUnavailableError(
                "YAMNet sound-event detection is disabled via configuration.",
                code="MODEL_UNAVAILABLE",
            )
        if self._runtime is not None and self._labels is not None:
            return self._runtime, self._labels

        with self._init_lock:
            if self._runtime is not None and self._labels is not None:
                return self._runtime, self._labels
            if self._model_path is None or not self._model_path.is_file():
                hint = self._model_path.name if self._model_path is not None else "yamnet.tflite"
                logger.warning("YAMNet model missing at configured path: %s", self._model_path)
                raise ModelUnavailableError(
                    f"YAMNet model file '{hint}' was not found. "
                    "See docs/phase-2b-acoustic-intelligence.md for acquisition instructions.",
                    code="MODEL_UNAVAILABLE",
                    details={"model_filename": hint},
                )
            # Verify SHA-256 BEFORE opening the file with the native LiteRT interpreter.
            actual_sha256 = self._verify_model_integrity(self._model_path)
            labels = load_yamnet_labels(self._class_map_path, self._model_path)
            runtime = LiteRTYamnetRuntime(self._model_path)
            self._model_sha256 = actual_sha256[:16].lower()
            self._labels = labels
            self._runtime = runtime
            logger.info(
                "Loaded YAMNet runtime (%s, %d classes, sha256=%s)",
                runtime.runtime_name,
                len(labels),
                self._model_sha256,
            )
            return runtime, labels

    def detect_buffer(
        self,
        buffer: AudioBuffer,
        recording_id: str,
        config: EventDetectionConfig | None = None,
    ) -> EventDetectionResult:
        started = time.perf_counter()
        cfg = config or EventDetectionConfig()
        runtime, labels = self._ensure_loaded()

        waveform_16k, prep_info = preprocess_for_yamnet(buffer)
        hop_samples = max(1, int(round(cfg.patch_hop_seconds * YAMNET_SAMPLE_RATE_HZ)))
        frames = slice_yamnet_frames(waveform_16k, hop_samples, runtime.input_length)

        score_rows = [runtime.predict_frame(frames[i]) for i in range(frames.shape[0])]
        frame_scores = np.stack(score_rows, axis=0)

        warnings: list[str] = []
        if buffer.duration_seconds < (YAMNET_WINDOW_SAMPLES / YAMNET_SAMPLE_RATE_HZ):
            warnings.append(
                "Recording is shorter than YAMNet's 0.975s analysis window and was zero-padded for inference."
            )

        try:
            events, top_classes = segment_frame_predictions(
                frame_scores=frame_scores,
                class_labels=labels,
                hop_seconds=hop_samples / YAMNET_SAMPLE_RATE_HZ,
                window_seconds=runtime.input_length / YAMNET_SAMPLE_RATE_HZ,
                audio_duration_seconds=buffer.duration_seconds,
                config=cfg,
            )
        except ValueError as exc:
            raise AnalysisError(
                f"Sound-event model produced invalid frame predictions: {exc}",
                code="INVALID_MODEL_OUTPUT",
            ) from exc

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        prep_info["num_yamnet_frames"] = int(frames.shape[0])
        prep_info["window_seconds"] = runtime.input_length / YAMNET_SAMPLE_RATE_HZ
        prep_info["hop_seconds"] = round(hop_samples / YAMNET_SAMPLE_RATE_HZ, 4)
        if self._model_sha256:
            prep_info["model_sha256_prefix"] = self._model_sha256

        return EventDetectionResult(
            recording_id=recording_id,
            model_id=YAMNET_MODEL_ID,
            model_version=YAMNET_MODEL_VERSION,
            prediction_granularity="frame",
            taxonomy="audioset_521",
            config=cfg,
            events=events,
            total_events=len(events),
            limit=len(events) if events else None,
            offset=0,
            has_more=False,
            events_truncated=False,
            top_classes=top_classes,
            frame_count=int(frames.shape[0]),
            metadata=AnalysisMetadata(
                processing_duration_ms=elapsed_ms,
                runtime=runtime.runtime_name,
                engine_name="yamnet-litert",
                engine_version=YAMNET_MODEL_VERSION,
                preprocessing=prep_info,
                execution_mode="local_cpu",
                completed_at=datetime.now(timezone.utc),
            ),
            warnings=warnings,
            status="ready",
        )

    def detect(
        self, audio: AudioRef, options: EventDetectionOptions | None = None
    ) -> SoundEventResult:
        if self._storage is None:
            raise AnalysisError("StorageBackend is required to execute SoundEventEngine.detect().")
        buffer = load_audio_ref(self._storage, audio, read_only=True)
        opts = options or EventDetectionOptions()
        cfg = EventDetectionConfig(
            threshold=opts.threshold,
            release_threshold=min(opts.threshold * 0.6, opts.threshold),
            min_duration_s=opts.min_duration_s,
            merge_gap_s=opts.merge_gap_s,
            patch_hop_seconds=opts.patch_hop_seconds,
            top_k_classes=opts.top_k,
        )
        res = self.detect_buffer(buffer, audio.recording_id, cfg)
        return SoundEventResult(
            model_name=res.model_id,
            model_version=res.model_version,
            prediction_granularity="frame",
            events=[
                SoundEventSegment(
                    event_id=e.event_id,
                    label=e.class_name,
                    start_s=e.start_s,
                    end_s=e.end_s,
                    confidence=e.confidence,
                    source_model=res.model_id,
                    taxonomy=res.taxonomy,
                )
                for e in res.events
            ],
            summary={tc.class_name: tc.max_score for tc in res.top_classes},
        )

    def close(self) -> None:
        with self._init_lock:
            if self._runtime is not None:
                self._runtime.close()
                self._runtime = None
