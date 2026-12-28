import hashlib
import io
import wave
from pathlib import Path

from serein.audio.ffmpeg import FFmpegClient
from serein.audio.ingestion import AudioIngestionPipeline
from serein.audio.processing import AudioProcessor
from serein.core.config import Settings
from serein.core.exceptions import (
    CorruptedAudioError,
    PayloadTooLargeError,
    UnsupportedMediaError,
    ValidationError,
)
from tests.fixtures import generate_sine_wav_bytes

import pytest


def _build_pipeline(settings: Settings) -> AudioIngestionPipeline:
    ffmpeg = FFmpegClient(
        ffmpeg_path=settings.ffmpeg_path,
        ffprobe_path=settings.ffprobe_path,
        timeout_seconds=settings.ffmpeg_timeout_seconds,
    )
    processor = AudioProcessor(
        ffmpeg,
        canonical_sample_rate_hz=settings.canonical_sample_rate_hz,
        canonical_max_channels=settings.canonical_max_channels,
        waveform_peaks_bins=settings.waveform_peaks_bins,
    )
    return AudioIngestionPipeline(
        settings=settings,
        ffmpeg_client=ffmpeg,
        audio_processor=processor,
    )


def test_ingestion_extracts_metadata_converts_canonical_and_peaks(
    test_settings: Settings, require_ffmpeg: None, tmp_path: Path
) -> None:
    wav_bytes = generate_sine_wav_bytes(
        duration_seconds=1.0, sample_rate_hz=22050, channels=1, frequency_hz=440.0, amplitude=0.5
    )
    pipeline = _build_pipeline(test_settings)
    workspace = tmp_path / "work"
    workspace.mkdir()

    result = pipeline.process_stream(
        source=io.BytesIO(wav_bytes),
        filename="traffic_sample.wav",
        content_type="audio/wav",
        title="Traffic Sample",
        workspace_dir=workspace,
    )

    assert result.sha256_hash == hashlib.sha256(wav_bytes).hexdigest()
    assert result.metadata.sample_rate_hz == 22050
    assert result.metadata.channels == 1
    assert abs(result.metadata.duration_seconds - 1.0) < 0.05
    assert result.canonical.codec == "pcm_s16le"
    assert result.canonical.sample_rate_hz == 44100
    assert result.canonical.channels == 1
    assert result.canonical.bit_depth == 16

    with wave.open(str(result.canonical_path), "rb") as wf:
        assert wf.getframerate() == 44100
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2

    assert result.waveform.bin_count == test_settings.waveform_peaks_bins
    assert len(result.waveform.peaks) == result.waveform.bin_count
    assert result.waveform.peak_dbfs is not None
    assert -8.0 < result.waveform.peak_dbfs < -4.0  # 0.5 amplitude sine is ~ -6.02 dBFS
    assert result.waveform.rms_dbfs is not None
    assert -11.0 < result.waveform.rms_dbfs < -7.0  # RMS is ~ -9.03 dBFS


def test_ingestion_rejects_invalid_extension_and_mime(
    test_settings: Settings, tmp_path: Path
) -> None:
    pipeline = _build_pipeline(test_settings)
    workspace = tmp_path / "work"
    workspace.mkdir()

    with pytest.raises(UnsupportedMediaError):
        pipeline.process_stream(
            source=io.BytesIO(b"hello"),
            filename="notes.txt",
            content_type="text/plain",
            title=None,
            workspace_dir=workspace,
        )

    with pytest.raises(UnsupportedMediaError):
        pipeline.process_stream(
            source=io.BytesIO(b"RIFF\x00\x00\x00\x00WAVE"),
            filename="fake.wav",
            content_type="image/png",
            title=None,
            workspace_dir=workspace,
        )


def test_ingestion_rejects_corrupted_signature_and_truncated_audio(
    test_settings: Settings, require_ffmpeg: None, tmp_path: Path
) -> None:
    pipeline = _build_pipeline(test_settings)
    workspace = tmp_path / "work"
    workspace.mkdir()

    with pytest.raises(CorruptedAudioError):
        pipeline.process_stream(
            source=io.BytesIO(b"NOT_A_REAL_WAV_FILE_DATA"),
            filename="broken.wav",
            content_type="audio/wav",
            title=None,
            workspace_dir=workspace,
        )

    # Valid RIFF/WAVE header truncated mid-header or mid-payload
    good_wav = generate_sine_wav_bytes(duration_seconds=0.5, sample_rate_hz=16000)
    with pytest.raises(CorruptedAudioError) as exc_info:
        pipeline.process_stream(
            source=io.BytesIO(good_wav[:60]),
            filename="truncated.wav",
            content_type="audio/wav",
            title=None,
            workspace_dir=workspace,
        )
    assert exc_info.value.code == "TRUNCATED_WAV"

    # Even if longer than min_duration_seconds, truncated WAV must still be rejected
    with pytest.raises(CorruptedAudioError) as exc_info:
        pipeline.process_stream(
            source=io.BytesIO(good_wav[: len(good_wav) // 2]),
            filename="half_truncated.wav",
            content_type="audio/wav",
            title=None,
            workspace_dir=workspace,
        )
    assert exc_info.value.code == "TRUNCATED_WAV"


def test_ingestion_rejects_oversized_and_too_short_uploads(
    test_settings: Settings, require_ffmpeg: None, tmp_path: Path
) -> None:
    pipeline = _build_pipeline(test_settings)
    workspace = tmp_path / "work"
    workspace.mkdir()

    oversized = b"RIFF" + (b"\x00" * (test_settings.max_upload_bytes + 10))
    with pytest.raises(PayloadTooLargeError):
        pipeline.process_stream(
            source=io.BytesIO(oversized),
            filename="huge.wav",
            content_type="audio/wav",
            title=None,
            workspace_dir=workspace,
        )

    too_short = generate_sine_wav_bytes(duration_seconds=0.02, sample_rate_hz=16000)
    with pytest.raises(ValidationError) as exc_info:
        pipeline.process_stream(
            source=io.BytesIO(too_short),
            filename="blip.wav",
            content_type="audio/wav",
            title=None,
            workspace_dir=workspace,
        )
    assert exc_info.value.code == "DURATION_TOO_SHORT"
