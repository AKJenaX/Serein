from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from serein.audio.io import load_audio_buffer, save_audio_buffer
from serein.core.exceptions import ProcessingError
from serein.domain.audio import AudioBuffer, AudioRef, FreqBand, TimeSpan


def test_time_span_and_freq_band_validation() -> None:
    span = TimeSpan(start_s=1.0, end_s=3.5)
    assert span.duration_seconds == pytest.approx(2.5)
    assert span.overlaps(TimeSpan(start_s=2.0, end_s=4.0))
    assert not span.overlaps(TimeSpan(start_s=3.5, end_s=5.0))

    with pytest.raises(ValueError):
        TimeSpan(start_s=2.0, end_s=2.0)

    band = FreqBand(low_hz=200.0, high_hz=2000.0)
    assert band.high_hz > band.low_hz
    with pytest.raises(ValueError):
        FreqBand(low_hz=1000.0, high_hz=500.0)


def test_audio_ref_and_buffer_invariants() -> None:
    ref = AudioRef(
        recording_id="rec-1",
        storage_key="recordings/rec-1/canonical.wav",
        role="canonical",
        sample_rate_hz=44100,
        channels=2,
        channel_layout="stereo",
        sample_format="pcm_s16le",
        frame_count=44100,
        duration_seconds=1.0,
        original_ref_key="recordings/rec-1/original.mp3",
    )
    assert ref.channels == 2

    with pytest.raises(ValueError):
        AudioRef(
            recording_id="rec-1",
            storage_key="recordings/rec-1/canonical.wav",
            role="canonical",
            sample_rate_hz=44100,
            channels=2,
            channel_layout="mono",
            sample_format="pcm_s16le",
            frame_count=44100,
            duration_seconds=1.0,
            original_ref_key="recordings/rec-1/original.mp3",
        )

    samples = np.zeros((1, 4410), dtype=np.float32)
    ro = AudioBuffer(samples=samples, sample_rate_hz=44100, channel_layout="mono", read_only=True)
    assert not ro.samples.flags.writeable
    with pytest.raises(ValueError):
        ro.samples[0, 0] = 0.5

    rw = ro.copy(read_only=False)
    rw.samples[0, 0] = 0.25
    assert ro.samples[0, 0] == 0.0

    with pytest.raises(ValueError):
        AudioBuffer(
            samples=np.zeros(100, dtype=np.float32),
            sample_rate_hz=44100,
            channel_layout="mono",
        )


def test_mono_and_stereo_roundtrip_and_resample(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr

    mono = (0.4 * np.sin(2.0 * np.pi * 440.0 * t))[np.newaxis, :]
    mono_buf = AudioBuffer(samples=mono, sample_rate_hz=sr, channel_layout="mono")
    mono_path = tmp_path / "mono.wav"
    save_audio_buffer(mono_buf, mono_path, subtype="PCM_16")
    loaded_mono = load_audio_buffer(mono_path)
    assert loaded_mono.channels == 1
    assert loaded_mono.channel_layout == "mono"
    assert loaded_mono.sample_rate_hz == sr
    assert loaded_mono.frame_count == sr
    assert np.max(np.abs(loaded_mono.samples - mono)) < 1e-4

    left = 0.3 * np.sin(2.0 * np.pi * 300.0 * t)
    right = 0.5 * np.sin(2.0 * np.pi * 900.0 * t)
    stereo = np.vstack([left, right]).astype(np.float32)
    stereo_buf = AudioBuffer(samples=stereo, sample_rate_hz=sr, channel_layout="stereo")
    stereo_float_path = tmp_path / "stereo_f32.wav"
    save_audio_buffer(stereo_buf, stereo_float_path, subtype="FLOAT")
    loaded_stereo = load_audio_buffer(stereo_float_path)
    assert loaded_stereo.channels == 2
    assert loaded_stereo.channel_layout == "stereo"
    assert np.allclose(loaded_stereo.samples, stereo, atol=1e-6)

    # Resample 48 kHz -> 44.1 kHz
    sr_48 = 48000
    t_48 = np.arange(sr_48, dtype=np.float32) / sr_48
    src_48 = np.vstack([0.3 * np.sin(2.0 * np.pi * 440.0 * t_48)] * 2).astype(np.float32)
    path_48 = tmp_path / "src_48k.wav"
    sf.write(str(path_48), src_48.T, sr_48, subtype="FLOAT")
    resampled = load_audio_buffer(path_48, target_sample_rate_hz=44100)
    assert resampled.sample_rate_hz == 44100
    assert resampled.channels == 2
    assert abs(resampled.duration_seconds - 1.0) < 0.002


def test_io_rejects_non_finite_and_missing_files(tmp_path: Path) -> None:
    bad = np.array([[0.0, np.nan, 0.2]], dtype=np.float32)
    bad_buf = AudioBuffer(samples=bad, sample_rate_hz=44100, channel_layout="mono")
    with pytest.raises(ProcessingError) as exc_info:
        save_audio_buffer(bad_buf, tmp_path / "nan.wav")
    assert exc_info.value.code == "NON_FINITE_AUDIO"

    with pytest.raises(ProcessingError) as exc_info:
        load_audio_buffer(tmp_path / "does_not_exist.wav")
    assert exc_info.value.code == "AUDIO_FILE_MISSING"
