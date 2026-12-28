from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from serein.domain.audio import AudioRef, TimeSpan
from serein.domain.plan import TransformationPlan


@dataclass(frozen=True, slots=True)
class AnalysisOptions:
    n_fft: int = 2048
    hop_length: int = 512
    compute_ecoacoustic_indices: bool = True
    compute_hpss: bool = True
    generate_spectrogram: bool = False


@dataclass(frozen=True, slots=True)
class AudioAnalysisResult:
    engine_name: str
    engine_version: str
    profile: dict[str, Any]
    spectrogram_storage_key: str | None = None


@dataclass(frozen=True, slots=True)
class EventDetectionOptions:
    threshold: float = 0.2
    min_duration_s: float = 0.25
    merge_gap_s: float = 0.2
    patch_hop_seconds: float = 0.48
    top_k: int = 10


@dataclass(frozen=True, slots=True)
class SoundEventSegment:
    event_id: str
    label: str
    start_s: float
    end_s: float
    confidence: float
    source_model: str
    taxonomy: str = "audioset"


@dataclass(frozen=True, slots=True)
class SoundEventResult:
    model_name: str
    model_version: str
    prediction_granularity: Literal["frame", "clip"]
    events: list[SoundEventSegment]
    summary: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SeparationOptions:
    overlap_seconds: float = 1.0
    preserve_stereo: bool = True
    reranking_candidates: int = 1


@dataclass(frozen=True, slots=True)
class SeparationResult:
    target: AudioRef
    residual: AudioRef
    engine_name: str
    residual_method: Literal["native", "subtracted"]
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class AppliedOperation:
    op_id: str
    label: str
    action: str
    mode: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TransformResult:
    output_path: Path
    sample_rate_hz: int
    channels: int
    frame_count: int
    duration_seconds: float
    bit_depth: int
    size_bytes: int
    execution_mode: Literal["stem_separated", "dsp_fallback"]
    applied_operations: list[AppliedOperation]
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class GenerationOptions:
    negative_prompt: str | None = None
    cfg_scale: float = 6.0
    steps: int = 50
    seed: int = -1
    sample_rate_hz: int = 44100


@dataclass(frozen=True, slots=True)
class GenerationResult:
    audio: AudioRef
    model_id: str
    seed: int
    duration_seconds: float


class AudioAnalysisEngine(Protocol):
    """Extracts acoustic features, loudness, spectral descriptors, and indices."""

    def analyze(
        self, audio: AudioRef, options: AnalysisOptions | None = None
    ) -> AudioAnalysisResult: ...


class SoundEventEngine(Protocol):
    """Detects sound events and returns timestamped or clip-level predictions."""

    def detect(
        self, audio: AudioRef, options: EventDetectionOptions | None = None
    ) -> SoundEventResult: ...


class SourceSeparationEngine(Protocol):
    """Isolates a requested acoustic component and returns aligned target + residual."""

    def separate(
        self,
        audio: AudioRef,
        target_description: str,
        time_spans: list[TimeSpan] | None = None,
        options: SeparationOptions | None = None,
    ) -> SeparationResult: ...


class AudioTransformationEngine(Protocol):
    """Applies deterministic DSP transformations and safe reconstruction."""

    def transform(
        self,
        source_path: Path,
        plan: TransformationPlan,
        output_path: Path,
        *,
        stems: dict[str, Path] | None = None,
        residual_path: Path | None = None,
    ) -> TransformResult: ...


class GenerativeAudioEngine(Protocol):
    """Synthesizes replacement audio components (future remote GPU / API)."""

    def generate(
        self,
        prompt: str,
        duration_seconds: float,
        references: list[AudioRef] | None = None,
        options: GenerationOptions | None = None,
    ) -> GenerationResult: ...
