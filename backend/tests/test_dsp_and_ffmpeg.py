import hashlib
import math
import os
from pathlib import Path

import numpy as np
import pytest

from serein.audio.engines.transform_dsp import (
    ScipyDspTransformationEngine,
    _apply_eq_band,
    _apply_safe_limiter,
    _estimate_true_peak_linear,
)
from serein.audio.engines.unavailable import (
    UnavailableGenerativeAudioEngine,
    UnavailableSourceSeparationEngine,
)
from serein.audio.evaluate import evaluate_audio_buffers, evaluate_audio_files
from serein.audio.ffmpeg import (
    EqualizerFilter,
    FFmpegClient,
    HighPassFilter,
    LimiterFilter,
    LowPassFilter,
    VolumeFilter,
)
from serein.audio.io import load_audio_buffer, save_audio_buffer
from serein.core.exceptions import (
    ModelUnavailableError,
    TransformationError,
    UnsupportedActionError,
    ValidationError,
)
from serein.domain.audio import AudioBuffer, AudioRef, FreqBand, TimeSpan
from serein.domain.plan import (
    ActionType,
    CompressionParams,
    EQBand,
    EQBandType,
    ExecutionMode,
    MasteringSettings,
    OperationParameters,
    PreservationConstraints,
    ReductionMode,
    TargetSelector,
    TransformationPlan,
    TransformOperation,
)


def _rms_db(samples: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    return 20.0 * math.log10(max(rms, 1e-12))


def _write_two_tone_stereo(path: Path, sr: int = 44100, duration_s: float = 3.0) -> None:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    low_tone = 0.25 * np.sin(2.0 * np.pi * 200.0 * t)
    high_tone = 0.25 * np.sin(2.0 * np.pi * 2000.0 * t)
    left = low_tone + high_tone
    right = low_tone * 0.9 + high_tone * 1.1
    buf = AudioBuffer(
        samples=np.vstack([left, right]).astype(np.float32),
        sample_rate_hz=sr,
        channel_layout="stereo",
    )
    save_audio_buffer(buf, path, subtype="PCM_16")


def test_dsp_band_attenuation_and_fallback_metadata(tmp_path: Path) -> None:
    src = tmp_path / "source.wav"
    out = tmp_path / "render.wav"
    _write_two_tone_stereo(src, duration_s=2.0)
    src_hash_before = hashlib.sha256(src.read_bytes()).hexdigest()

    plan = TransformationPlan(
        plan_id="p-band",
        recording_id="rec-1",
        operations=[
            TransformOperation(
                op_id="op_cut_high",
                order=1,
                target=TargetSelector(
                    label="horn",
                    freq_band_hz=FreqBand(low_hz=1200.0, high_hz=3500.0),
                ),
                action=ActionType.SUPPRESS,
                intensity=0.7,  # ~ -10.46 dB
            )
        ],
    )

    engine = ScipyDspTransformationEngine()
    result = engine.transform(src, plan, out)

    assert hashlib.sha256(src.read_bytes()).hexdigest() == src_hash_before
    assert result.execution_mode == "dsp_fallback"
    assert any("does not perform semantic source separation" in w for w in result.warnings)
    assert result.sample_rate_hz == 44100
    assert result.channels == 2
    assert result.bit_depth == 16
    assert abs(result.duration_seconds - 2.0) < 0.001

    report = evaluate_audio_files(src, out, plan=plan, execution_mode=result.execution_mode)
    assert report.metrics.nan_count == 0
    assert report.metrics.inf_count == 0
    assert report.metrics.clipped_samples == 0
    assert report.semantic_evaluation.status == "not_evaluated"
    assert len(report.operation_deltas) == 1
    assert report.operation_deltas[0].rms_delta_db is not None
    assert report.operation_deltas[0].rms_delta_db < -8.0

    # Confirm 200 Hz component stayed largely intact while 2000 Hz dropped sharply
    src_buf = load_audio_buffer(src)
    out_buf = load_audio_buffer(out)
    from scipy import signal

    low_sos = signal.butter(4, [100 / 22050, 400 / 22050], btype="bandpass", output="sos")
    high_sos = signal.butter(4, [1500 / 22050, 2500 / 22050], btype="bandpass", output="sos")
    low_delta = _rms_db(signal.sosfiltfilt(low_sos, out_buf.samples, axis=1)) - _rms_db(
        signal.sosfiltfilt(low_sos, src_buf.samples, axis=1)
    )
    high_delta = _rms_db(signal.sosfiltfilt(high_sos, out_buf.samples, axis=1)) - _rms_db(
        signal.sosfiltfilt(high_sos, src_buf.samples, axis=1)
    )
    assert abs(low_delta) < 1.0
    assert high_delta < -8.5


def test_dsp_time_region_crossfade_eq_compression_and_limiter(tmp_path: Path) -> None:
    src = tmp_path / "src.wav"
    out = tmp_path / "out.wav"
    sr = 44100
    t = np.arange(sr * 3, dtype=np.float32) / sr
    sine = (0.35 * np.sin(2.0 * np.pi * 440.0 * t))[np.newaxis, :]
    save_audio_buffer(AudioBuffer(sine, sr, "mono"), src, subtype="PCM_16")

    plan = TransformationPlan(
        plan_id="p-time",
        recording_id="rec-2",
        operations=[
            TransformOperation(
                op_id="op_mute_mid",
                order=1,
                target=TargetSelector(
                    label="horn",
                    time_ranges=[TimeSpan(start_s=1.0, end_s=2.0)],
                ),
                action=ActionType.SUPPRESS,
                parameters=OperationParameters(
                    gain_db=-12.0,
                    fade_ms=40.0,
                    eq_bands=[EQBand(type=EQBandType.HIGH_SHELF, freq_hz=2000.0, gain_db=-2.0)],
                    compression=CompressionParams(threshold_dbfs=-20.0, ratio=2.0),
                ),
            )
        ],
    )

    engine = ScipyDspTransformationEngine()
    res = engine.transform(src, plan, out)
    assert res.channels == 1

    src_buf = load_audio_buffer(src)
    out_buf = load_audio_buffer(out)
    # Untouched start region remains nearly identical
    assert np.allclose(out_buf.samples[:, : int(0.9 * sr)], src_buf.samples[:, : int(0.9 * sr)], atol=1e-4)
    # Middle attenuated region dropped by ~12 dB (plus mild compression)
    mid_delta = _rms_db(out_buf.samples[:, int(1.2 * sr) : int(1.8 * sr)]) - _rms_db(
        src_buf.samples[:, int(1.2 * sr) : int(1.8 * sr)]
    )
    assert mid_delta < -10.0

    # Verify crossfade produced no abrupt step discontinuity at t=1.0s
    boundary = out_buf.samples[0, int(0.99 * sr) : int(1.05 * sr)]
    max_step = float(np.max(np.abs(np.diff(boundary))))
    assert max_step < 0.05

    # Safety limiter test (+18 dB boost must not clip)
    boost_out = tmp_path / "boost.wav"
    boost_plan = TransformationPlan(
        plan_id="p-boost",
        recording_id="rec-2",
        operations=[
            TransformOperation(
                op_id="op_enhance",
                order=1,
                target=TargetSelector(label="ambience"),
                action=ActionType.ENHANCE,
                parameters=OperationParameters(gain_db=18.0),
            )
        ],
        mastering=MasteringSettings(enable_limiter=True, limiter_ceiling_dbfs=-1.0),
    )
    boost_res = engine.transform(src, boost_plan, boost_out)
    assert any("limiter engaged" in w.lower() for w in boost_res.warnings)
    boost_report = evaluate_audio_files(src, boost_out, plan=boost_plan)
    assert boost_report.metrics.clipped_samples == 0
    assert boost_report.metrics.output_peak_dbfs is not None
    assert boost_report.metrics.output_peak_dbfs <= -0.95


def test_dsp_rejects_unsupported_actions_and_source_overwrite(tmp_path: Path) -> None:
    src = tmp_path / "src.wav"
    out = tmp_path / "out.wav"
    _write_two_tone_stereo(src, duration_s=1.0)
    engine = ScipyDspTransformationEngine()

    for bad_action in (ActionType.REPLACE, ActionType.TRANSFORM):
        plan = TransformationPlan(
            plan_id="bad",
            recording_id="rec",
            operations=[
                TransformOperation(
                    op_id="op1",
                    order=1,
                    target=TargetSelector(label="horn"),
                    action=bad_action,
                )
            ],
        )
        with pytest.raises(UnsupportedActionError):
            engine.transform(src, plan, out)

    sep_plan = TransformationPlan(
        plan_id="sep",
        recording_id="rec",
        execution_mode=ExecutionMode.STEM_SEPARATED,
        operations=[
            TransformOperation(
                op_id="op1",
                order=1,
                target=TargetSelector(label="horn"),
                action=ActionType.SUPPRESS,
            )
        ],
    )
    with pytest.raises(UnsupportedActionError):
        engine.transform(src, sep_plan, out)

    overwrite_plan = TransformationPlan(
        plan_id="ow",
        recording_id="rec",
        operations=[
            TransformOperation(
                op_id="op1",
                order=1,
                target=TargetSelector(label="all"),
                action=ActionType.PRESERVE,
            )
        ],
    )
    with pytest.raises(TransformationError):
        engine.transform(src, overwrite_plan, src)

    # Unavailable placeholder engines raise 503 ModelUnavailableError explicitly
    ref = AudioRef(
        recording_id="rec",
        storage_key="recordings/rec/canonical.wav",
        role="canonical",
        sample_rate_hz=44100,
        channels=2,
        channel_layout="stereo",
        sample_format="pcm_s16le",
        frame_count=44100,
        duration_seconds=1.0,
        original_ref_key="recordings/rec/original.wav",
    )
    with pytest.raises(ModelUnavailableError):
        UnavailableSourceSeparationEngine().separate(ref, "car horn")
    with pytest.raises(ModelUnavailableError):
        UnavailableGenerativeAudioEngine().generate("soft rain", 3.0)


def test_ffmpeg_run_filtergraph(tmp_path: Path, require_ffmpeg: None) -> None:
    src = tmp_path / "src.wav"
    out = tmp_path / "filtered.wav"
    _write_two_tone_stereo(src, duration_s=1.0)
    ff = FFmpegClient()

    ff.run_filtergraph(
        src,
        out,
        filters=[
            HighPassFilter(freq_hz=400.0),
            EqualizerFilter(freq_hz=2000.0, gain_db=-3.0, width_q=1.2),
            LowPassFilter(freq_hz=8000.0),
            VolumeFilter(gain_db=-6.0),
            LimiterFilter(limit_db=-1.0),
        ],
        sample_rate_hz=44100,
        channels=2,
    )
    assert out.is_file()
    src_buf = load_audio_buffer(src)
    out_buf = load_audio_buffer(out)
    assert out_buf.channels == 2
    assert out_buf.sample_rate_hz == 44100
    assert _rms_db(out_buf.samples) < _rms_db(src_buf.samples) - 6.0

    # Reject raw strings and dangerous FFmpeg filtergraph constructs (F-03)
    dangerous_inputs = [
        "amovie='/etc/passwd'[s];[in][s]amix=inputs=2",
        "movie=secret.mp4",
        "afir=dry=1",
        "sendcmd=f=cmd.txt",
        "volume=-3dB;aresample=8000",
        "[in]volume=-3dB[out]",
        "volume=-3dB\nmalicious",
    ]
    for bad in dangerous_inputs:
        with pytest.raises(ValidationError) as exc_info:
            ff.run_filtergraph(src, out, filters=[bad])  # type: ignore[list-item]
        assert exc_info.value.code == "INVALID_FILTER_SPEC"

    # Reject invalid numeric parameter bounds
    with pytest.raises(ValidationError):
        ff.run_filtergraph(src, out, filters=[VolumeFilter(gain_db=999.0)])
    with pytest.raises(ValidationError):
        ff.run_filtergraph(src, out, filters=[HighPassFilter(freq_hz=float("nan"))])

    # Reject direct overwrite and hardlink alias overwrite
    with pytest.raises(ValidationError):
        ff.run_filtergraph(src, src, filters=[VolumeFilter(gain_db=-3.0)])
    hardlink = tmp_path / "src_hardlink.wav"
    try:
        os.link(src, hardlink)
    except OSError:
        pass
    else:
        with pytest.raises(ValidationError):
            ff.run_filtergraph(src, hardlink, filters=[VolumeFilter(gain_db=-3.0)])

    with pytest.raises(ValidationError):
        ff.run_filtergraph(src, out, filters=[])
    with pytest.raises(ValidationError):
        ff.run_filtergraph(src, out, filters=[VolumeFilter(gain_db=-3.0)], codec="mp3")


def test_rbj_eq_matches_requested_db_gain_stereo_and_positive_negative() -> None:
    """F-01: Zero-phase RBJ peaking/shelving EQ must NOT double requested dB gain."""
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Trim edges slightly when measuring steady-state RMS
    sl = slice(sr // 4, -sr // 4)

    # -6 dB bell at 1 kHz (stereo asymmetric)
    s_1k = np.vstack([
        0.2 * np.sin(2.0 * np.pi * 1000.0 * t),
        0.4 * np.sin(2.0 * np.pi * 1000.0 * t),
    ]).astype(np.float32)
    out_bell_cut = _apply_eq_band(s_1k, EQBand(type=EQBandType.BELL, freq_hz=1000.0, gain_db=-6.0, q=1.0), sr)
    assert np.isfinite(out_bell_cut).all()
    for ch in (0, 1):
        delta = _rms_db(out_bell_cut[ch, sl]) - _rms_db(s_1k[ch, sl])
        assert abs(delta - (-6.0)) < 0.25, f"ch {ch}: expected -6 dB, got {delta:.2f} dB"

    # +6 dB bell at 1 kHz
    out_bell_boost = _apply_eq_band(s_1k, EQBand(type=EQBandType.BELL, freq_hz=1000.0, gain_db=6.0, q=1.0), sr)
    assert np.isfinite(out_bell_boost).all()
    delta_boost = _rms_db(out_bell_boost[0, sl]) - _rms_db(s_1k[0, sl])
    assert abs(delta_boost - 6.0) < 0.25

    # -4 dB low shelf measured at 50 Hz
    s_50 = np.vstack([0.3 * np.sin(2.0 * np.pi * 50.0 * t)] * 2).astype(np.float32)
    out_ls = _apply_eq_band(s_50, EQBand(type=EQBandType.LOW_SHELF, freq_hz=200.0, gain_db=-4.0, q=0.7), sr)
    assert np.isfinite(out_ls).all()
    delta_ls = _rms_db(out_ls[0, sl]) - _rms_db(s_50[0, sl])
    assert abs(delta_ls - (-4.0)) < 0.3

    # +4 dB high shelf measured at 8 kHz
    s_8k = np.vstack([0.2 * np.sin(2.0 * np.pi * 8000.0 * t)] * 2).astype(np.float32)
    out_hs = _apply_eq_band(s_8k, EQBand(type=EQBandType.HIGH_SHELF, freq_hz=2000.0, gain_db=4.0, q=0.7), sr)
    assert np.isfinite(out_hs).all()
    delta_hs = _rms_db(out_hs[0, sl]) - _rms_db(s_8k[0, sl])
    assert abs(delta_hs - 4.0) < 0.3


def test_dynamic_limiter_controls_spikes_without_crushing_body_or_stereo_balance() -> None:
    """F-02: Single/multiple loud transients must NOT drop the entire recording body."""
    sr = 44100
    t = np.arange(sr * 3, dtype=np.float32) / sr
    left = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.1 * np.sin(2.0 * np.pi * 440.0 * t)
    sig = np.vstack([left, right]).astype(np.float32)

    # Inject loud transients on Left channel at multiple positions (0.8s and 2.1s)
    sig[0, int(0.8 * sr)] = 5.0
    sig[0, int(2.1 * sr)] = -4.5

    limited, engaged = _apply_safe_limiter(sig, -1.0, sample_rate_hz=sr)
    assert engaged is True
    assert np.isfinite(limited).all()

    ceiling_lin = 10.0 ** (-1.0 / 20.0)
    assert float(np.max(np.abs(limited))) <= ceiling_lin + 1e-5
    tp_db = 20.0 * math.log10(max(_estimate_true_peak_linear(limited), 1e-12))
    assert tp_db <= -0.95

    # Untouched audio body far from spikes must stay virtually identical (< 0.1 dB change)
    body_slice = slice(int(0.1 * sr), int(0.6 * sr))
    mid_slice = slice(int(1.2 * sr), int(1.8 * sr))
    for seg in (body_slice, mid_slice):
        body_delta = _rms_db(limited[0, seg]) - _rms_db(sig[0, seg])
        assert abs(body_delta) < 0.1, f"Body collapsed by {body_delta:.2f} dB"

        # Stereo L/R ratio preserved under linked limiting
        ratio_before = _rms_db(sig[0, seg]) - _rms_db(sig[1, seg])
        ratio_after = _rms_db(limited[0, seg]) - _rms_db(limited[1, seg])
        assert abs(ratio_after - ratio_before) < 0.05


def test_resample_48k_to_44k_before_limiting_preserves_true_peak_ceiling(tmp_path: Path) -> None:
    """F-05: 48 kHz -> 44.1 kHz resampling must happen before limiting so TP stays capped."""
    src48 = tmp_path / "src48.wav"
    out44 = tmp_path / "out44.wav"
    sig48 = np.zeros((1, 48000), dtype=np.float32)
    sig48[0, ::4] = 0.9
    sig48[0, 1::4] = 0.9
    sig48[0, 2::4] = -0.9
    sig48[0, 3::4] = -0.9
    save_audio_buffer(AudioBuffer(sig48, 48000, "mono"), src48, subtype="PCM_16")

    plan = TransformationPlan(
        plan_id="p48",
        recording_id="r48",
        operations=[
            TransformOperation(
                op_id="boost",
                order=1,
                target=TargetSelector(label="all"),
                action=ActionType.ENHANCE,
                parameters=OperationParameters(gain_db=6.0),
            )
        ],
        mastering=MasteringSettings(enable_limiter=True, limiter_ceiling_dbfs=-1.0),
    )
    res = ScipyDspTransformationEngine().transform(src48, plan, out44)
    assert res.sample_rate_hz == 44100

    report = evaluate_audio_files(
        src48,
        out44,
        plan=plan,
        execution_mode=res.execution_mode,
        expected_sample_rate_hz=44100,
    )
    by_name = {c.name: c.status for c in report.checks}
    assert by_name["sample_rate_consistency"] == "pass"
    assert report.metrics.output_true_peak_dbfs is not None
    assert report.metrics.output_true_peak_dbfs <= -0.95


def test_dsp_rejects_soft_mask_and_warns_on_future_parameters(tmp_path: Path) -> None:
    """F-08: Do not silently ignore unimplemented reduction modes or future-only params."""
    src = tmp_path / "src.wav"
    out = tmp_path / "out.wav"
    _write_two_tone_stereo(src, duration_s=1.0)
    engine = ScipyDspTransformationEngine()

    soft_mask_plan = TransformationPlan(
        plan_id="p-sm",
        recording_id="r",
        operations=[
            TransformOperation(
                op_id="op1",
                order=1,
                target=TargetSelector(label="horn"),
                action=ActionType.SUPPRESS,
                parameters=OperationParameters(reduction_mode=ReductionMode.SOFT_MASK),
            )
        ],
    )
    with pytest.raises(UnsupportedActionError) as exc_info:
        engine.transform(src, soft_mask_plan, out)
    assert exc_info.value.code == "UNSUPPORTED_REDUCTION_MODE"

    warn_plan = TransformationPlan(
        plan_id="p-warn",
        recording_id="r",
        preservation=PreservationConstraints(preserve_residual=False, residual_gain_db=-3.0),
        operations=[
            TransformOperation(
                op_id="op1",
                order=1,
                target=TargetSelector(label="horn"),
                action=ActionType.SUPPRESS,
                parameters=OperationParameters(dynamic_threshold_dbfs=-18.0),
            )
        ],
    )
    res = engine.transform(src, warn_plan, out)
    assert any("dynamic masking parameters" in w for w in res.warnings)
    assert any("preserve_residual" in w for w in res.warnings)
