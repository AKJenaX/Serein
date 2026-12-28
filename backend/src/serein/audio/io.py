from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
import soxr

from serein.core.exceptions import ProcessingError
from serein.domain.audio import AudioBuffer, AudioRef, infer_channel_layout
from serein.storage.base import StorageBackend

WavSubtype = Literal["PCM_16", "FLOAT"]


def load_audio_buffer(
    path: Path,
    *,
    target_sample_rate_hz: int | None = None,
    read_only: bool = False,
) -> AudioBuffer:
    """Load an audio file into a contiguous float32 AudioBuffer shaped (channels, frames)."""
    if not path.is_file():
        raise ProcessingError(f"Audio file not found: {path}", code="AUDIO_FILE_MISSING")

    try:
        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    except (sf.SoundFileError, OSError, ValueError) as exc:
        raise ProcessingError(
            f"Failed to read audio buffer from '{path.name}': {exc}",
            code="AUDIO_READ_FAILED",
        ) from exc

    if data.shape[0] == 0:
        raise ProcessingError(f"Audio file '{path.name}' contains zero frames.", code="EMPTY_AUDIO")

    try:
        layout = infer_channel_layout(int(data.shape[1]))
    except ValueError as exc:
        raise ProcessingError(str(exc), code="UNSUPPORTED_CHANNEL_COUNT") from exc

    # SoundFile returns (frames, channels); SEREIN standardizes on (channels, frames).
    samples = np.ascontiguousarray(data.T, dtype=np.float32)

    if target_sample_rate_hz is not None and target_sample_rate_hz != sample_rate:
        if target_sample_rate_hz <= 0:
            raise ProcessingError("target_sample_rate_hz must be positive.")
        resampled_channels = [
            soxr.resample(samples[ch], sample_rate, target_sample_rate_hz, quality="HQ")
            for ch in range(samples.shape[0])
        ]
        samples = np.ascontiguousarray(np.vstack(resampled_channels), dtype=np.float32)
        sample_rate = target_sample_rate_hz

    if not np.isfinite(samples).all():
        raise ProcessingError(
            f"Loaded audio '{path.name}' contains non-finite (NaN/Inf) samples.",
            code="NON_FINITE_AUDIO",
        )

    return AudioBuffer(
        samples=samples,
        sample_rate_hz=int(sample_rate),
        channel_layout=layout,
        read_only=read_only,
    )


def save_audio_buffer(
    buffer: AudioBuffer,
    path: Path,
    *,
    subtype: WavSubtype = "PCM_16",
) -> int:
    """Persist an AudioBuffer as a WAV file after verifying finite samples."""
    if not np.isfinite(buffer.samples).all():
        raise ProcessingError(
            "Refusing to write audio buffer containing NaN or Inf samples.",
            code="NON_FINITE_AUDIO",
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    # Transpose back from (channels, frames) to SoundFile's (frames, channels).
    interleaved = np.ascontiguousarray(buffer.samples.T, dtype=np.float32)
    try:
        sf.write(str(path), interleaved, buffer.sample_rate_hz, format="WAV", subtype=subtype)
    except (sf.SoundFileError, OSError, ValueError) as exc:
        raise ProcessingError(
            f"Failed to write WAV output to '{path.name}': {exc}",
            code="AUDIO_WRITE_FAILED",
        ) from exc

    return path.stat().st_size


def load_audio_ref(
    storage: StorageBackend,
    audio_ref: AudioRef,
    *,
    target_sample_rate_hz: int | None = None,
    read_only: bool = False,
) -> AudioBuffer:
    """Load an AudioRef from a StorageBackend into memory."""
    path = storage.resolve_path(audio_ref.storage_key)
    buf = load_audio_buffer(
        path,
        target_sample_rate_hz=target_sample_rate_hz,
        read_only=read_only,
    )
    if audio_ref.time_offset_seconds > 0.0:
        buf.time_offset_seconds = audio_ref.time_offset_seconds
    return buf
