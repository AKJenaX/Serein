from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class RecordingStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class JobType(StrEnum):
    INGEST = "ingest"
    ANALYZE = "analyze"
    DETECT_EVENTS = "detect_events"
    SEPARATE = "separate"
    TRANSFORM = "transform"
    GENERATE = "generate"
    EVALUATE = "evaluate"


class AudioVariant(StrEnum):
    CANONICAL = "canonical"
    ORIGINAL = "original"


@dataclass(frozen=True, slots=True)
class ProbedAudioInfo:
    """Structured audio properties returned by FFprobe."""

    format_name: str
    codec_name: str
    duration_seconds: float
    sample_rate_hz: int
    channels: int
    channel_layout: str | None
    bit_depth: int | None
    bit_rate_bps: int | None
    sample_count: int | None
    raw_probe: dict[str, Any]


@dataclass(frozen=True, slots=True)
class WaveformData:
    """Normalized peak envelope extracted from the canonical PCM WAV."""

    bin_count: int
    duration_seconds: float
    sample_rate_hz: int
    channels: int
    peak_dbfs: float | None
    rms_dbfs: float | None
    peaks: list[list[float]]  # [[min, max], ...] in [-1.0, 1.0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_count": self.bin_count,
            "duration_seconds": self.duration_seconds,
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "peak_dbfs": self.peak_dbfs,
            "rms_dbfs": self.rms_dbfs,
            "peaks": self.peaks,
        }


@dataclass(frozen=True, slots=True)
class CanonicalAudioInfo:
    """Properties of the canonical internal PCM WAV."""

    codec: str
    sample_rate_hz: int
    channels: int
    bit_depth: int
    duration_seconds: float
    size_bytes: int
