from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EVENT_CLASSIFICATION_DISCLAIMER = (
    "Sound-event detection estimates frame-level and segment-level AudioSet class scores "
    "from the mixed waveform. These scores are uncalibrated model outputs and do NOT "
    "represent isolated waveforms or source-separation confidence."
)


class FeatureMeta(BaseModel):
    n_fft: int = Field(gt=0)
    hop_length: int = Field(gt=0)
    window: str
    overlap_ratio: float = Field(ge=0.0, lt=1.0)
    sample_rate_hz: int = Field(gt=0)
    channel_policy: str


class FeatureSummary(BaseModel):
    mean: float | None = None
    min: float | None = None
    max: float | None = None
    p90: float | None = None


class AcousticFeature(BaseModel):
    name: str
    unit: str
    summary: FeatureSummary
    timestamps_s: list[float]
    values: list[float]
    meta: FeatureMeta
    downsampled: bool = False


class SilenceRegion(BaseModel):
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    duration_seconds: float = Field(gt=0.0)
    mean_rms_dbfs: float | None = None


class MelSpectrogramPreview(BaseModel):
    n_mels: int = Field(gt=0)
    frame_count: int = Field(gt=0)
    freq_min_hz: float = Field(ge=0.0)
    freq_max_hz: float = Field(gt=0.0)
    timestamps_s: list[float]
    mel_frequencies_hz: list[float]
    db_min: float
    db_max: float
    values_db: list[list[float]]  # shape: n_mels x frame_count


class AcousticSummary(BaseModel):
    peak_amplitude: float = Field(ge=0.0)
    peak_dbfs: float | None = None
    rms_dbfs: float | None = None
    integrated_lufs: float | None = None
    crest_factor_db: float | None = None
    dynamic_range_db: float | None = None
    dc_offset: float = Field(ge=0.0)
    stereo_correlation: float | None = None
    silence_ratio: float = Field(ge=0.0, le=1.0)
    acoustic_complexity_index: float | None = None
    spectral_entropy: float | None = None


class AnalysisMetadata(BaseModel):
    processing_duration_ms: float = Field(ge=0.0)
    runtime: str
    engine_name: str
    engine_version: str
    preprocessing: dict[str, Any] = Field(default_factory=dict)
    execution_mode: str
    completed_at: datetime


class AcousticAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_fft: int = Field(default=2048, ge=256, le=8192)
    hop_length: int = Field(default=512, ge=64, le=4096)
    window: Literal["hann", "hamming", "blackman"] = "hann"
    silence_threshold_dbfs: float = Field(default=-50.0, ge=-90.0, le=-10.0)
    min_silence_duration_s: float = Field(default=0.2, ge=0.05, le=10.0)
    generate_spectrogram: bool = True

    @model_validator(mode="after")
    def _validate_fft_params(self) -> "AcousticAnalysisRequest":
        if self.n_fft & (self.n_fft - 1) != 0:
            raise ValueError("n_fft must be a power of 2 (e.g., 256, 512, 1024, 2048, 4096, 8192).")
        if self.hop_length > self.n_fft:
            raise ValueError("hop_length must be less than or equal to n_fft.")
        min_hop = max(64, self.n_fft // 8)
        if self.hop_length < min_hop:
            raise ValueError(
                f"hop_length ({self.hop_length}) must be >= {min_hop} (n_fft // 8) to stay within memory and CPU budgets."
            )
        return self


class AcousticProfile(BaseModel):
    recording_id: str
    status: Literal["ready", "failed"] = "ready"
    sample_rate_hz: int = Field(gt=0)
    channels: int = Field(ge=1, le=2)
    channel_policy: str
    duration_seconds: float = Field(gt=0.0)
    summary: AcousticSummary
    frequency_distribution: dict[str, float]
    features: dict[str, AcousticFeature]
    silence_regions: list[SilenceRegion]
    mel_spectrogram: MelSpectrogramPreview | None = None
    metadata: AnalysisMetadata


class EventDetectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(default=0.25, gt=0.0, le=1.0)
    release_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    min_duration_s: float = Field(default=0.25, ge=0.05, le=30.0)
    merge_gap_s: float = Field(default=0.25, ge=0.0, le=5.0)
    patch_hop_seconds: float = Field(default=0.48, ge=0.1, le=0.975)
    smoothing_window_frames: int = Field(default=3, ge=1, le=11)
    top_k_classes: int = Field(default=15, ge=1, le=50)

    @property
    def resolved_release_threshold(self) -> float:
        if self.release_threshold is not None:
            return self.release_threshold
        return round(self.threshold * 0.6, 4)

    @model_validator(mode="after")
    def _validate_segmentation_params(self) -> "EventDetectionConfig":
        if self.smoothing_window_frames % 2 == 0:
            raise ValueError("smoothing_window_frames must be an odd integer (e.g., 1, 3, 5, 7).")
        if self.release_threshold is not None and self.release_threshold > self.threshold:
            raise ValueError(
                f"release_threshold ({self.release_threshold}) must be <= threshold ({self.threshold})."
            )
        return self


class SoundEvent(BaseModel):
    event_id: str
    class_name: str
    class_index: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
    peak_score: float = Field(ge=0.0, le=1.0)
    mean_score: float = Field(ge=0.0, le=1.0)
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    duration_seconds: float = Field(gt=0.0)
    frame_count: int = Field(ge=1)
    first_frame_index: int = Field(ge=0)
    last_frame_index: int = Field(ge=0)


class ClassActivitySummary(BaseModel):
    class_index: int = Field(ge=0)
    class_name: str
    max_score: float = Field(ge=0.0, le=1.0)
    mean_score: float = Field(ge=0.0, le=1.0)
    event_count: int = Field(ge=0)
    total_duration_seconds: float = Field(ge=0.0)


class EventDetectionResult(BaseModel):
    recording_id: str
    job_id: str | None = None
    model_id: str
    model_version: str
    prediction_granularity: Literal["frame", "clip"] = "frame"
    taxonomy: str = "audioset_521"
    config: EventDetectionConfig
    events: list[SoundEvent]
    total_events: int = 0
    limit: int | None = None
    offset: int = 0
    has_more: bool = False
    events_truncated: bool = False
    top_classes: list[ClassActivitySummary]
    frame_count: int = Field(ge=0)
    metadata: AnalysisMetadata
    warnings: list[str] = Field(default_factory=list)
    status: Literal["ready", "failed"] = "ready"
    disclaimer: str = EVENT_CLASSIFICATION_DISCLAIMER
