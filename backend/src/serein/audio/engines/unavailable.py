from serein.audio.engines.base import (
    GenerationOptions,
    GenerationResult,
    SeparationOptions,
    SeparationResult,
)
from serein.core.exceptions import ModelUnavailableError
from serein.domain.audio import AudioRef, TimeSpan


class UnavailableSourceSeparationEngine:
    """Explicit placeholder until a remote GPU separation backend is configured (Phase 3+)."""

    def separate(
        self,
        audio: AudioRef,
        target_description: str,
        time_spans: list[TimeSpan] | None = None,
        options: SeparationOptions | None = None,
    ) -> SeparationResult:
        raise ModelUnavailableError(
            "Neural source separation is not configured in Phase 2A. "
            "Connect a remote SourceSeparationEngine (e.g., SAM-Audio or AudioSep) in Phase 3+.",
            code="SEPARATION_ENGINE_UNAVAILABLE",
            details={"recording_id": audio.recording_id, "target_description": target_description},
        )


class UnavailableGenerativeAudioEngine:
    """Explicit placeholder until a remote generative audio backend is configured (Phase 5)."""

    def generate(
        self,
        prompt: str,
        duration_seconds: float,
        references: list[AudioRef] | None = None,
        options: GenerationOptions | None = None,
    ) -> GenerationResult:
        raise ModelUnavailableError(
            "Generative audio replacement is not configured in Phase 2A. "
            "Connect a remote GenerativeAudioEngine in Phase 5.",
            code="GENERATIVE_ENGINE_UNAVAILABLE",
            details={"prompt": prompt, "duration_seconds": duration_seconds},
        )
