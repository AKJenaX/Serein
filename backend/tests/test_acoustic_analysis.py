import math
import time

import numpy as np
import pytest

from serein.audio.engines.analysis_scipy import ScipyAcousticAnalysisEngine, _build_mel_filterbank
from serein.core.exceptions import AnalysisError
from serein.domain.analysis import AcousticAnalysisRequest
from serein.domain.audio import AudioBuffer, infer_channel_layout


def _buf(samples: np.ndarray, sr: int = 44100) -> AudioBuffer:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    return AudioBuffer(
        samples=arr,
        sample_rate_hz=sr,
        channel_layout=infer_channel_layout(int(arr.shape[0])),
    )


def test_silence_profile_finite_and_valid_mel_bounds() -> None:
    engine = ScipyAcousticAnalysisEngine()
    buf = _buf(np.zeros((1, 44100), dtype=np.float32))
    profile, mel = engine.analyze_buffer(buf, "rec-silence")

    assert profile.summary.peak_amplitude == 0.0
    assert profile.summary.peak_dbfs is None
    assert profile.summary.rms_dbfs is None
    assert profile.summary.integrated_lufs is None
    assert profile.summary.silence_ratio == 1.0
    assert len(profile.silence_regions) == 1
    assert profile.silence_regions[0].duration_seconds == pytest.approx(1.0, abs=0.05)
    assert profile.summary.acoustic_complexity_index is None
    assert profile.summary.spectral_entropy is None
    assert sum(profile.frequency_distribution.values()) == 0.0

    for feat in profile.features.values():
        assert all(math.isfinite(v) for v in feat.values)
        assert all(math.isfinite(t) for t in feat.timestamps_s)

    assert mel is not None
    assert mel.db_min < mel.db_max
    flat = np.asarray(mel.values_db, dtype=np.float64)
    assert np.isfinite(flat).all()
    assert float(np.min(flat)) >= mel.db_min - 0.1
    assert float(np.max(flat)) <= mel.db_max + 0.1


def test_constant_amplitude_dc_and_zcr() -> None:
    engine = ScipyAcousticAnalysisEngine()
    buf = _buf(np.full((1, 44100), 0.25, dtype=np.float32))
    profile, _ = engine.analyze_buffer(buf, "rec-dc", AcousticAnalysisRequest(generate_spectrogram=False))

    assert profile.summary.dc_offset == pytest.approx(0.25, abs=1e-4)
    assert profile.summary.peak_amplitude == pytest.approx(0.25, abs=1e-5)
    assert profile.summary.rms_dbfs == pytest.approx(20.0 * math.log10(0.25), abs=0.1)
    assert profile.features["zero_crossing_rate"].summary.mean == 0.0
    assert profile.mel_spectrogram is None


@pytest.mark.parametrize("freq_hz,expected_band", [(440.0, "low_mid"), (1000.0, "mid"), (5000.0, "presence")])
def test_sine_wave_spectral_accuracy(freq_hz: float, expected_band: str) -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    wave = (0.5 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    engine = ScipyAcousticAnalysisEngine()
    profile, mel = engine.analyze_buffer(_buf(wave, sr), f"rec-sine-{int(freq_hz)}")

    # Centroid & rolloff track a pure tone closely; bandwidth is small.
    centroid = profile.features["spectral_centroid"].summary.mean
    rolloff = profile.features["spectral_rolloff"].summary.mean
    bw = profile.features["spectral_bandwidth"].summary.mean
    zcr = profile.features["zero_crossing_rate"].summary.mean
    assert centroid is not None and abs(centroid - freq_hz) < 40.0
    assert rolloff is not None and abs(rolloff - freq_hz) < 80.0
    assert bw is not None and bw < 150.0
    expected_zcr = (2.0 * freq_hz) / sr
    assert zcr is not None and abs(zcr - expected_zcr) < 0.005

    dominant = max(profile.frequency_distribution.items(), key=lambda kv: kv[1])[0]
    assert dominant == expected_band
    assert profile.summary.silence_ratio == 0.0
    assert profile.summary.spectral_entropy is not None and profile.summary.spectral_entropy < 0.35
    assert mel is not None and mel.n_mels == 64


def test_multi_tone_mixture_and_white_noise_entropy() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    mix = (0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.3 * np.sin(2.0 * np.pi * 3000.0 * t)).astype(np.float32)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.2, size=sr).astype(np.float32)

    engine = ScipyAcousticAnalysisEngine()
    p_mix, _ = engine.analyze_buffer(_buf(mix, sr), "rec-mix")
    p_noise, _ = engine.analyze_buffer(_buf(noise, sr), "rec-noise")

    assert p_mix.frequency_distribution["bass"] > 0.2
    assert p_mix.frequency_distribution["high_mid"] > 0.2
    assert (p_noise.summary.spectral_entropy or 0.0) > 0.90
    assert (p_noise.summary.spectral_entropy or 0.0) > (p_mix.summary.spectral_entropy or 1.0)
    assert (p_noise.features["zero_crossing_rate"].summary.mean or 0.0) > 0.45
    assert (p_noise.features["spectral_centroid"].summary.mean or 0.0) > 8000.0


def test_impulse_signal_triggers_spectral_flux_and_crest() -> None:
    sr = 44100
    sig = np.zeros(sr, dtype=np.float32)
    sig[sr // 2] = 0.9
    engine = ScipyAcousticAnalysisEngine()
    profile, _ = engine.analyze_buffer(_buf(sig, sr), "rec-impulse")

    assert (profile.summary.crest_factor_db or 0.0) > 35.0
    assert (profile.features["spectral_flux"].summary.max or 0.0) > 0.5
    assert (profile.summary.acoustic_complexity_index or 0.0) > 0.0


def test_stereo_policy_correlation_and_per_channel_dc() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    tone = (0.4 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    # Anti-correlated stereo with opposite DC offsets (+0.1, -0.1)
    stereo = np.stack([tone + 0.1, -tone - 0.1], axis=0)
    engine = ScipyAcousticAnalysisEngine()
    profile, _ = engine.analyze_buffer(_buf(stereo, sr), "rec-stereo")

    assert profile.channels == 2
    assert profile.channel_policy == "stereo_incoherent_power_average"
    assert profile.summary.stereo_correlation is not None
    assert profile.summary.stereo_correlation == pytest.approx(-1.0, abs=0.01)
    # Worst absolute channel DC must be ~0.1, never cancelled to 0.0
    assert profile.summary.dc_offset == pytest.approx(0.1, abs=1e-3)
    # Anti-phase stereo must NOT cancel energy/silence/frequency distribution.
    # The intentional +0.1/-0.1 DC offset adds unbinned <20 Hz power (AC 0.08 vs DC 0.01).
    assert profile.summary.rms_dbfs == pytest.approx(20.0 * math.log10(math.sqrt(0.4**2 / 2.0 + 0.1**2)), abs=0.1)
    assert profile.summary.silence_ratio == 0.0
    assert profile.frequency_distribution["mid"] > 0.80


def test_stereo_modes_consistent_and_asymmetric() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    s_low = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    s_high = (0.4 * np.sin(2.0 * np.pi * 3000.0 * t)).astype(np.float32)
    engine = ScipyAcousticAnalysisEngine()

    p_mono, _ = engine.analyze_buffer(_buf(s_low, sr), "m")
    p_ident, _ = engine.analyze_buffer(_buf(np.stack([s_low, s_low], axis=0), sr), "id")
    p_anti, _ = engine.analyze_buffer(_buf(np.stack([s_low, -s_low], axis=0), sr), "anti")
    p_asym, _ = engine.analyze_buffer(_buf(np.stack([s_low, s_high], axis=0), sr), "asym")

    assert p_ident.summary.rms_dbfs == p_mono.summary.rms_dbfs
    assert p_anti.summary.rms_dbfs == p_mono.summary.rms_dbfs
    assert p_anti.summary.silence_ratio == 0.0
    assert p_anti.frequency_distribution == p_mono.frequency_distribution
    assert p_asym.frequency_distribution["low_mid"] == pytest.approx(0.5, abs=0.05)
    assert p_asym.frequency_distribution["high_mid"] == pytest.approx(0.5, abs=0.05)


def test_aci_thresholding_distinguishes_steady_vs_modulated() -> None:
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    steady = (0.5 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    env = (0.5 + 0.45 * np.sin(2.0 * np.pi * 4.0 * t)).astype(np.float32)
    am = (steady * env).astype(np.float32)
    rng = np.random.default_rng(7)
    noise = np.clip(rng.normal(0.0, 0.2, size=sr * 2), -1.0, 1.0).astype(np.float32)
    mix = (
        0.25 * np.sin(2.0 * np.pi * 300.0 * t)
        + 0.25 * env * np.sin(2.0 * np.pi * 1500.0 * t)
        + 0.08 * noise
    ).astype(np.float32)
    near_sil = (10.0 ** (-130.0 / 20.0) * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)

    engine = ScipyAcousticAnalysisEngine()
    p_steady, _ = engine.analyze_buffer(_buf(steady, sr), "aci-steady")
    p_am, _ = engine.analyze_buffer(_buf(am, sr), "aci-am")
    p_noise, _ = engine.analyze_buffer(_buf(noise, sr), "aci-noise")
    p_mix, _ = engine.analyze_buffer(_buf(mix, sr), "aci-mix")
    p_nsil, _ = engine.analyze_buffer(_buf(near_sil, sr), "aci-nsil")

    assert p_steady.summary.acoustic_complexity_index is not None
    assert p_steady.summary.acoustic_complexity_index < 2.0
    assert (p_am.summary.acoustic_complexity_index or 0.0) > (p_steady.summary.acoustic_complexity_index * 2.0)
    assert (p_noise.summary.acoustic_complexity_index or 0.0) > 100.0
    assert (p_mix.summary.acoustic_complexity_index or 0.0) > (p_steady.summary.acoustic_complexity_index * 10.0)
    assert p_nsil.summary.acoustic_complexity_index is None


def test_chunk_boundary_equivalence_and_budget_guard() -> None:
    sr = 44100
    t = np.arange(int(sr * 2.5), dtype=np.float64) / sr
    sig = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) + 0.2 * np.sin(2.0 * np.pi * 2200.0 * t)).astype(np.float32)
    sig[int(sr * 1.2) : int(sr * 1.6)] = 0.0  # silence spanning chunk boundaries
    buf = _buf(np.stack([sig, sig * 0.8], axis=0), sr)

    p_big, m_big = ScipyAcousticAnalysisEngine(chunk_frames=512).analyze_buffer(buf, "c-big")
    p_small, m_small = ScipyAcousticAnalysisEngine(chunk_frames=17).analyze_buffer(buf, "c-small")

    assert p_big.summary == p_small.summary
    assert p_big.frequency_distribution == p_small.frequency_distribution
    assert p_big.silence_regions == p_small.silence_regions
    assert p_big.features["spectral_flux"].summary == p_small.features["spectral_flux"].summary
    assert p_big.features["spectral_centroid"].values == p_small.features["spectral_centroid"].values
    assert m_big is not None and m_small is not None
    assert m_big.values_db == m_small.values_db

    # Budget guard rejects requests exceeding max_analysis_frames before allocating STFT arrays
    capped = ScipyAcousticAnalysisEngine(max_analysis_frames=50)
    with pytest.raises(AnalysisError) as exc_info:
        capped.analyze_buffer(buf, "c-cap")
    assert exc_info.value.code == "ANALYSIS_BUDGET_EXCEEDED"
    assert exc_info.value.status_code == 422


def test_mel_filterbank_no_empty_rows_at_coarse_fft() -> None:
    for sr in (16000, 22050, 44100, 48000):
        for n_fft in (256, 512, 2048):
            fb, _ = _build_mel_filterbank(sr, n_fft, 64)
            assert np.all(np.sum(fb, axis=1) > 0.0), f"Dead mel row at sr={sr}, n_fft={n_fft}"


def test_very_short_audio_and_multiple_sample_rates() -> None:
    engine = ScipyAcousticAnalysisEngine()
    # Ultra-short clip (< 256 samples)
    tiny = _buf(np.sin(2.0 * np.pi * 440.0 * np.arange(120, dtype=np.float32) / 44100.0), 44100)
    p_tiny, mel_tiny = engine.analyze_buffer(tiny, "rec-tiny")
    assert p_tiny.features["rms_energy"].meta.n_fft == 256
    assert len(p_tiny.features["rms_energy"].values) >= 1
    assert mel_tiny is not None and mel_tiny.frame_count >= 1

    for sr in (16000, 22050, 44100, 48000):
        t = np.arange(sr // 2, dtype=np.float64) / sr
        tone = (0.5 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
        p, _ = engine.analyze_buffer(_buf(tone, sr), f"rec-{sr}")
        assert p.sample_rate_hz == sr
        assert p.features["spectral_centroid"].summary.mean == pytest.approx(1000.0, abs=50.0)


def test_invalid_buffers_rejected() -> None:
    engine = ScipyAcousticAnalysisEngine()
    with pytest.raises(AnalysisError, match="empty"):
        engine.analyze_buffer(_buf(np.zeros((1, 0), dtype=np.float32)), "rec-empty")

    bad = np.zeros((1, 1024), dtype=np.float32)
    bad[0, 10] = float("nan")
    with pytest.raises(AnalysisError, match="NaN|Inf"):
        engine.analyze_buffer(_buf(bad), "rec-nan")


def test_acoustic_profiling_downsampling_and_cpu_latency() -> None:
    sr = 44100
    duration_s = 10.0
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    sig = 0.3 * np.sin(2.0 * np.pi * 440.0 * t) + 0.1 * np.sin(2.0 * np.pi * 2200.0 * t)
    engine = ScipyAcousticAnalysisEngine(max_frame_bins=240, spectrogram_max_frames=300)

    t0 = time.perf_counter()
    profile, mel = engine.analyze_buffer(_buf(sig, sr), "rec-10s")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert profile.features["rms_energy"].downsampled is True
    assert len(profile.features["rms_energy"].values) == 240
    assert mel is not None and mel.frame_count == 300
    assert elapsed_ms < 5000.0  # Comfortable CPU latency guard on 10s @ 44.1 kHz
