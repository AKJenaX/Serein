from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

AudioRole = Literal["original", "canonical", "stem", "residual", "generated", "rendered"]
ChannelLayout = Literal["mono", "stereo"]
SampleFormat = Literal["pcm_s16le", "pcm_f32le"]


class TimeSpan(BaseModel):
    """Half-open time range [start_s, end_s) in seconds relative to recording start."""

    model_config = ConfigDict(frozen=True)

    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_order(self) -> "TimeSpan":
        if self.end_s <= self.start_s:
            raise ValueError("end_s must be strictly greater than start_s.")
        return self

    @property
    def duration_seconds(self) -> float:
        return self.end_s - self.start_s

    def overlaps(self, other: "TimeSpan") -> bool:
        return self.start_s < other.end_s and other.start_s < self.end_s


class FreqBand(BaseModel):
    """Frequency range (low_hz, high_hz) for targeted DSP operations."""

    model_config = ConfigDict(frozen=True)

    low_hz: float = Field(gt=0.0)
    high_hz: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_order(self) -> "FreqBand":
        if self.high_hz <= self.low_hz:
            raise ValueError("high_hz must be strictly greater than low_hz.")
        return self


def infer_channel_layout(channels: int) -> ChannelLayout:
    if channels == 1:
        return "mono"
    if channels == 2:
        return "stereo"
    raise ValueError(f"Unsupported channel count {channels}; SEREIN expects 1 (mono) or 2 (stereo).")


@dataclass(frozen=True, slots=True)
class AudioRef:
    """Lightweight immutable pointer to a stored audio artifact passed across engines."""

    recording_id: str
    storage_key: str
    role: AudioRole
    sample_rate_hz: int
    channels: int
    channel_layout: ChannelLayout
    sample_format: SampleFormat
    frame_count: int
    duration_seconds: float
    original_ref_key: str
    parent_key: str | None = None
    time_offset_seconds: float = 0.0
    label: str | None = None

    def __post_init__(self) -> None:
        if not self.recording_id:
            raise ValueError("recording_id must not be empty.")
        if not self.storage_key:
            raise ValueError("storage_key must not be empty.")
        if not self.original_ref_key:
            raise ValueError("original_ref_key must not be empty.")
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive.")
        expected_layout = infer_channel_layout(self.channels)
        if self.channel_layout != expected_layout:
            raise ValueError(
                f"channel_layout '{self.channel_layout}' does not match channels={self.channels}."
            )
        if self.frame_count < 0:
            raise ValueError("frame_count must be non-negative.")
        if self.duration_seconds < 0.0:
            raise ValueError("duration_seconds must be non-negative.")
        if self.time_offset_seconds < 0.0:
            raise ValueError("time_offset_seconds must be non-negative.")


@dataclass(slots=True)
class AudioBuffer:
    """Canonical in-memory float32 audio buffer shaped (channels, frames)."""

    samples: np.ndarray
    sample_rate_hz: int
    channel_layout: ChannelLayout
    time_offset_seconds: float = 0.0
    read_only: bool = False

    def __post_init__(self) -> None:
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive.")
        if self.time_offset_seconds < 0.0:
            raise ValueError("time_offset_seconds must be non-negative.")
        if not isinstance(self.samples, np.ndarray):
            raise ValueError("samples must be a numpy.ndarray.")
        if self.samples.ndim != 2:
            raise ValueError(
                f"samples must be 2D with shape (channels, frames), got {self.samples.shape}."
            )
        if self.samples.dtype != np.float32:
            raise ValueError(f"samples dtype must be float32, got {self.samples.dtype}.")
        expected_layout = infer_channel_layout(self.samples.shape[0])
        if self.channel_layout != expected_layout:
            raise ValueError(
                f"channel_layout '{self.channel_layout}' does not match shape {self.samples.shape}."
            )
        if not self.samples.flags["C_CONTIGUOUS"]:
            self.samples = np.ascontiguousarray(self.samples, dtype=np.float32)
        if self.read_only:
            self.samples.setflags(write=False)

    @property
    def channels(self) -> int:
        return int(self.samples.shape[0])

    @property
    def frame_count(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.sample_rate_hz

    def copy(self, *, read_only: bool = False) -> "AudioBuffer":
        return AudioBuffer(
            samples=np.array(self.samples, dtype=np.float32, copy=True, order="C"),
            sample_rate_hz=self.sample_rate_hz,
            channel_layout=self.channel_layout,
            time_offset_seconds=self.time_offset_seconds,
            read_only=read_only,
        )
