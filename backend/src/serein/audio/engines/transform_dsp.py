import math
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soxr
from scipy import ndimage, signal

from serein.audio.engines.base import AppliedOperation, TransformResult
from serein.audio.io import load_audio_buffer, save_audio_buffer
from serein.core.exceptions import (
    PlanValidationError,
    TransformationError,
    UnsupportedActionError,
)
from serein.domain.audio import AudioBuffer, FreqBand, TimeSpan
from serein.domain.plan import (
    ActionType,
    CompressionParams,
    EQBand,
    EQBandType,
    ExecutionMode,
    ReductionMode,
    TransformationPlan,
    TransformOperation,
)

UNSUPPORTED_DSP_ACTIONS = {ActionType.REPLACE, ActionType.TRANSFORM}
CANONICAL_OUTPUT_SR = 44100
DEFAULT_ENHANCE_GAIN_DB = 3.0
TRUE_PEAK_CHUNK_FRAMES = 65536
TRUE_PEAK_OVERLAP_FRAMES = 64


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _resolve_gain_db(op: TransformOperation) -> float:
    if op.parameters.gain_db is not None:
        return float(op.parameters.gain_db)
    if op.action == ActionType.PRESERVE:
        return 0.0
    if op.action == ActionType.SUPPRESS:
        # Map intensity [0, 1] -> [0 dB, -36 dB] when gain_db not explicitly supplied.
        # At intensity=0.7, 20*log10(1 - 0.7) = -10.46 dB.
        if op.intensity >= 0.999:
            return -48.0
        return max(-48.0, 20.0 * math.log10(max(1e-3, 1.0 - op.intensity)))
    if op.action == ActionType.SOFTEN:
        # Gentle attenuation range: [0, -9 dB] across intensity [0, 1].
        return -9.0 * op.intensity
    if op.action == ActionType.ENHANCE:
        # Controlled boost range: [0, +6 dB] across intensity [0, 1].
        return min(6.0, DEFAULT_ENHANCE_GAIN_DB * max(0.0, op.intensity) * 2.0)
    return 0.0


def _uses_zero_phase(frame_count: int, n_sections: int) -> bool:
    return frame_count > 3 * (2 * n_sections + 1)


def _apply_sos(samples: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Apply SOS filter zero-phase when audio length permits, falling back to causal sosfilt."""
    use_zero_phase = _uses_zero_phase(samples.shape[1], sos.shape[0])
    out = np.empty_like(samples, dtype=np.float32)
    for ch in range(samples.shape[0]):
        x = samples[ch].astype(np.float64, copy=False)
        y = signal.sosfiltfilt(sos, x) if use_zero_phase else signal.sosfilt(sos, x)
        out[ch] = y.astype(np.float32, copy=False)
    return out


def _design_rbj_biquad_sos(
    band: EQBand, sample_rate_hz: int, *, zero_phase: bool = True
) -> np.ndarray:
    """Design RBJ Audio EQ Cookbook peaking/shelving biquad filter as float64 SOS.

    When applied via zero-phase `sosfiltfilt`, the magnitude response is squared
    (|H(w)|^2), which doubles the dB gain. Halving `gain_db` compensates so the
    resulting frequency response matches the exact requested dB gain.
    """
    omega = 2.0 * math.pi * band.freq_hz / sample_rate_hz
    cos_w = math.cos(omega)
    sin_w = math.sin(omega)
    alpha = sin_w / (2.0 * band.q)
    effective_gain_db = band.gain_db / 2.0 if zero_phase else band.gain_db
    amp = 10.0 ** (effective_gain_db / 40.0)

    if band.type == EQBandType.BELL:
        b0 = 1.0 + alpha * amp
        b1 = -2.0 * cos_w
        b2 = 1.0 - alpha * amp
        a0 = 1.0 + alpha / amp
        a1 = -2.0 * cos_w
        a2 = 1.0 - alpha / amp
    elif band.type == EQBandType.LOW_SHELF:
        beta = 2.0 * math.sqrt(amp) * alpha
        b0 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w + beta)
        b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w)
        b2 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w - beta)
        a0 = (amp + 1.0) + (amp - 1.0) * cos_w + beta
        a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w)
        a2 = (amp + 1.0) + (amp - 1.0) * cos_w - beta
    elif band.type == EQBandType.HIGH_SHELF:
        beta = 2.0 * math.sqrt(amp) * alpha
        b0 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w + beta)
        b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w)
        b2 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w - beta)
        a0 = (amp + 1.0) - (amp - 1.0) * cos_w + beta
        a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w)
        a2 = (amp + 1.0) - (amp - 1.0) * cos_w - beta
    else:
        raise PlanValidationError(f"Unsupported RBJ EQ band type: {band.type}")

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _apply_eq_band(samples: np.ndarray, band: EQBand, sample_rate_hz: int) -> np.ndarray:
    nyquist = sample_rate_hz / 2.0
    # Order=2 forward-backward via sosfiltfilt produces a clean effective 4th-order (24 dB/oct)
    # slope with lower pre-ringing than order=4 (which became 8th-order).
    if band.type == EQBandType.HIGH_PASS:
        sos = signal.butter(2, band.freq_hz / nyquist, btype="highpass", output="sos")
        return _apply_sos(samples, sos)
    if band.type == EQBandType.LOW_PASS:
        sos = signal.butter(2, band.freq_hz / nyquist, btype="lowpass", output="sos")
        return _apply_sos(samples, sos)
    if band.type == EQBandType.BAND_STOP:
        bw = band.freq_hz / max(0.25, band.q)
        low = max(10.0, band.freq_hz - bw / 2.0)
        high = min(nyquist * 0.99, band.freq_hz + bw / 2.0)
        if high <= low:
            return samples
        sos = signal.butter(2, [low / nyquist, high / nyquist], btype="bandstop", output="sos")
        return _apply_sos(samples, sos)
    if abs(band.gain_db) < 1e-4:
        return samples
    use_zero_phase = _uses_zero_phase(samples.shape[1], 1)
    sos = _design_rbj_biquad_sos(band, sample_rate_hz, zero_phase=use_zero_phase)
    return _apply_sos(samples, sos)


def _apply_band_gain(
    samples: np.ndarray, band: FreqBand, gain_linear: float, sample_rate_hz: int
) -> np.ndarray:
    """Attenuate or boost a frequency band via phase-aligned complement splitting."""
    if abs(gain_linear - 1.0) < 1e-5:
        return samples
    nyquist = sample_rate_hz / 2.0
    # Order=2 bandpass yields effective 4th-order zero-phase edges under sosfiltfilt.
    sos = signal.butter(
        2,
        [band.low_hz / nyquist, band.high_hz / nyquist],
        btype="bandpass",
        output="sos",
    )
    band_sig = _apply_sos(samples, sos)
    return (samples - band_sig) + band_sig * np.float32(gain_linear)


def _build_time_mask(
    frame_count: int,
    sample_rate_hz: int,
    time_ranges: list[TimeSpan] | None,
    fade_ms: float,
) -> np.ndarray:
    """Create a click-free raised-cosine [0, 1] envelope for targeted time spans."""
    if not time_ranges:
        return np.ones(frame_count, dtype=np.float32)

    mask = np.zeros(frame_count, dtype=np.float32)
    requested_fade = max(0, int(round(fade_ms * sample_rate_hz / 1000.0)))

    for span in time_ranges:
        start_idx = max(0, min(frame_count, int(round(span.start_s * sample_rate_hz))))
        end_idx = max(start_idx, min(frame_count, int(round(span.end_s * sample_rate_hz))))
        seg_len = end_idx - start_idx
        if seg_len <= 0:
            continue

        env = np.ones(seg_len, dtype=np.float32)
        fade_len = min(requested_fade, seg_len // 2)
        if fade_len > 0:
            ramp = (
                0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_len, dtype=np.float64)))
            ).astype(np.float32)
            env[:fade_len] = ramp
            env[-fade_len:] = ramp[::-1]

        np.maximum(mask[start_idx:end_idx], env, out=mask[start_idx:end_idx])

    return mask


def _apply_compression(
    samples: np.ndarray, params: CompressionParams, sample_rate_hz: int
) -> np.ndarray:
    """Stereo-linked block-RMS feed-forward compressor with smoothed attack/release."""
    frame_count = samples.shape[1]
    block_size = max(16, int(round(0.0025 * sample_rate_hz)))  # ~2.5 ms blocks
    num_blocks = max(1, math.ceil(frame_count / block_size))
    pad = num_blocks * block_size - frame_count

    mono_sq = np.mean(samples.astype(np.float64) ** 2, axis=0)
    if pad > 0:
        mono_sq = np.pad(mono_sq, (0, pad), mode="edge")
    block_rms = np.sqrt(np.mean(mono_sq.reshape(num_blocks, block_size), axis=1))
    block_db = 20.0 * np.log10(np.maximum(block_rms, 1e-8))

    over_db = np.maximum(0.0, block_db - params.threshold_dbfs)
    target_gr_db = -over_db * (1.0 - 1.0 / params.ratio)

    dt_ms = (block_size / sample_rate_hz) * 1000.0
    attack_coeff = math.exp(-dt_ms / max(0.1, params.attack_ms))
    release_coeff = math.exp(-dt_ms / max(1.0, params.release_ms))

    smooth_gr_db = np.empty_like(target_gr_db)
    state = 0.0
    for i, target in enumerate(target_gr_db):
        coeff = attack_coeff if target < state else release_coeff
        state = coeff * state + (1.0 - coeff) * float(target)
        smooth_gr_db[i] = state

    centers = (np.arange(num_blocks) + 0.5) * block_size
    frame_positions = np.arange(frame_count, dtype=np.float64)
    gr_db_frames = np.interp(frame_positions, centers, smooth_gr_db)
    gain_linear = (10.0 ** (gr_db_frames / 20.0)).astype(np.float32)
    return samples * gain_linear[np.newaxis, :]


def _true_peak_envelope(samples: np.ndarray) -> np.ndarray:
    """Stereo-linked 4x oversampled true-peak envelope aligned per frame with overlap padding."""
    channels, frames = samples.shape
    env = np.max(np.abs(samples), axis=0).astype(np.float32, copy=True)
    if frames < 8:
        return env

    for start in range(0, frames, TRUE_PEAK_CHUNK_FRAMES):
        end = min(frames, start + TRUE_PEAK_CHUNK_FRAMES)
        pad_l = min(TRUE_PEAK_OVERLAP_FRAMES, start)
        pad_r = min(TRUE_PEAK_OVERLAP_FRAMES, frames - end)
        seg = samples[:, start - pad_l : end + pad_r].astype(np.float64)
        up = signal.resample_poly(seg, up=4, down=1, axis=1)
        trim_l = pad_l * 4
        trim_len = (end - start) * 4
        core = np.abs(up[:, trim_l : trim_l + trim_len]).reshape(channels, end - start, 4)
        seg_tp = np.max(core, axis=(0, 2)).astype(np.float32)
        np.maximum(env[start:end], seg_tp, out=env[start:end])

    return env


def _estimate_true_peak_linear(samples: np.ndarray) -> float:
    return float(np.max(_true_peak_envelope(samples))) if samples.size > 0 else 0.0


def _apply_safe_limiter(
    samples: np.ndarray,
    ceiling_dbfs: float,
    *,
    sample_rate_hz: int = CANONICAL_OUTPUT_SR,
    attack_ms: float = 5.0,
    release_ms: float = 60.0,
) -> tuple[np.ndarray, bool]:
    """Stereo-linked lookahead dynamic true-peak limiter preserving untouched body levels."""
    ceiling_lin = _db_to_linear(ceiling_dbfs)
    if ceiling_lin <= 0.0:
        return np.zeros_like(samples, dtype=np.float32), False

    frames = samples.shape[1]
    tp_env = _true_peak_envelope(samples)
    raw_gain = np.minimum(1.0, ceiling_lin / np.maximum(tp_env, 1e-12)).astype(np.float32)
    if float(np.min(raw_gain)) >= 1.0 - 1e-6:
        return samples, False

    limited = samples.astype(np.float32, copy=True)
    # Up to 2 passes handles rare residual inter-sample overshoot introduced by gain modulation.
    for pass_idx in range(2):
        pass_env = tp_env if pass_idx == 0 else _true_peak_envelope(limited)
        req_gain = np.minimum(1.0, ceiling_lin / np.maximum(pass_env, 1e-12)).astype(np.float32)
        if pass_idx > 0 and float(np.min(req_gain)) >= 1.0 - 1e-5:
            break

        lookahead = max(1, min(frames, int(round(attack_ms * sample_rate_hz / 1000.0))))
        hold_size = min(max(1, 2 * lookahead + 1), max(1, frames))
        held = ndimage.minimum_filter1d(req_gain, size=hold_size, mode="nearest")
        attack_smooth = ndimage.uniform_filter1d(held, size=lookahead, mode="nearest").astype(
            np.float32
        )

        # Smooth exponential release over 2 ms blocks so brief spikes recover smoothly.
        block_size = max(1, int(round(0.002 * sample_rate_hz)))
        num_blocks = max(1, math.ceil(frames / block_size))
        pad = num_blocks * block_size - frames
        padded = np.pad(attack_smooth, (0, pad), mode="edge") if pad > 0 else attack_smooth
        block_min = np.min(padded.reshape(num_blocks, block_size), axis=1)

        dt_ms = (block_size / sample_rate_hz) * 1000.0
        alpha = math.exp(-dt_ms / max(1.0, release_ms))
        rel_blocks = np.empty_like(block_min, dtype=np.float64)
        state = 1.0
        for i in range(num_blocks):
            val = float(block_min[i])
            if val < state:
                state = val
            elif state < 1.0:
                state = 1.0 - alpha * (1.0 - state)
                if state > 0.9999:
                    state = 1.0
            rel_blocks[i] = state

        centers = (np.arange(num_blocks) + 0.5) * block_size
        release_env = np.interp(np.arange(frames, dtype=np.float64), centers, rel_blocks).astype(
            np.float32
        )

        gain = np.minimum(attack_smooth, release_env)
        np.minimum(gain, req_gain, out=gain)
        limited = (limited * gain[np.newaxis, :]).astype(np.float32, copy=False)

    # Hard sample guard only for floating-point rounding epsilon at ceiling boundary.
    np.clip(limited, -ceiling_lin, ceiling_lin, out=limited)
    return limited, True


def _apply_loudness_normalization(
    samples: np.ndarray, sample_rate_hz: int, target_lufs: float
) -> tuple[np.ndarray, str | None]:
    """Normalize integrated LUFS via pyloudnorm when clip duration permits."""
    if samples.shape[1] < int(0.4 * sample_rate_hz):
        return samples, "Skipped LUFS normalization: audio shorter than 0.4s BS.1770 minimum."
    meter = pyln.Meter(sample_rate_hz)
    data = samples.T.astype(np.float64)
    if samples.shape[0] == 1:
        data = data[:, 0]
    current_lufs = float(meter.integrated_loudness(data))
    if not math.isfinite(current_lufs) or current_lufs <= -70.0:
        return samples, "Skipped LUFS normalization: input audio is effectively silent."
    normalized = pyln.normalize.loudness(data, current_lufs, target_lufs)
    if normalized.ndim == 1:
        return normalized[np.newaxis, :].astype(np.float32), None
    return np.ascontiguousarray(normalized.T, dtype=np.float32), None


class ScipyDspTransformationEngine:
    """Deterministic float32 DSP engine implementing AudioTransformationEngine.

    Operates strictly in `dsp_fallback` mode when neural stems are absent and
    explicitly rejects unsupported semantic actions (`replace`, `transform`)
    or explicit `stem_separated` requests without provided stems.
    """

    def transform(
        self,
        source_path: Path,
        plan: TransformationPlan,
        output_path: Path,
        *,
        stems: dict[str, Path] | None = None,
        residual_path: Path | None = None,
    ) -> TransformResult:
        if source_path.resolve() == output_path.resolve():
            raise TransformationError(
                "Output render path must not overwrite the source/canonical audio file.",
                code="SOURCE_OVERWRITE_BLOCKED",
            )

        if plan.execution_mode == ExecutionMode.STEM_SEPARATED and not stems:
            raise UnsupportedActionError(
                "execution_mode='stem_separated' requires separated stems, which are not "
                "available in Phase 2A. Provide separated stems or use 'dsp_fallback' / 'auto'.",
                code="STEM_SEPARATION_REQUIRED",
            )

        if stems:
            raise UnsupportedActionError(
                "Stem-separated reconstruction requires a configured Phase 3 separation pipeline "
                "and is not enabled in Phase 2A DSP engine.",
                code="STEM_RECONSTRUCTION_NOT_ENABLED",
            )

        resolved_ops, warnings = plan.resolve_operations()
        for op in resolved_ops:
            if op.action in UNSUPPORTED_DSP_ACTIONS:
                raise UnsupportedActionError(
                    f"Action '{op.action}' (operation '{op.op_id}') is not supported by the "
                    "Phase 2A deterministic DSP engine. It requires Phase 3+ separation and/or "
                    "Phase 5 generative audio integration.",
                    code="UNSUPPORTED_DSP_ACTION",
                    details={"op_id": op.op_id, "action": op.action},
                )
            if op.parameters.reduction_mode == ReductionMode.SOFT_MASK:
                raise UnsupportedActionError(
                    f"reduction_mode='soft_mask' (operation '{op.op_id}') is not supported in "
                    "Phase 2A deterministic DSP mode. Use 'gain', 'band_attenuation', or "
                    "'time_region_attenuation', or omit reduction_mode.",
                    code="UNSUPPORTED_REDUCTION_MODE",
                    details={"op_id": op.op_id, "reduction_mode": op.parameters.reduction_mode},
                )
            if (
                op.parameters.dynamic_threshold_dbfs is not None
                or op.parameters.attack_ms is not None
                or op.parameters.release_ms is not None
            ):
                warnings.append(
                    f"Operation '{op.op_id}' sets dynamic masking parameters "
                    "(dynamic_threshold_dbfs/attack_ms/release_ms), which are not implemented "
                    "in Phase 2A and were ignored."
                )

        if not plan.preservation.preserve_residual or abs(plan.preservation.residual_gain_db) > 1e-6:
            warnings.append(
                "preservation.preserve_residual / residual_gain_db apply only in stem-separated "
                "mode (Phase 3+) and have no separate stem effect in dsp_fallback mode."
            )

        buffer: AudioBuffer = load_audio_buffer(source_path, read_only=False)
        plan.validate_against_audio(
            duration_seconds=buffer.duration_seconds,
            sample_rate_hz=buffer.sample_rate_hz,
        )

        # Explicitly note fallback mode — never imply frequency filtering separates sources.
        execution_mode = "dsp_fallback"
        warnings.append(
            "Executed in dsp_fallback mode using frequency/time-region DSP; "
            "this does not perform semantic source separation of overlapping sound sources."
        )

        working = buffer.samples.copy()
        applied: list[AppliedOperation] = []

        for op in resolved_ops:
            if op.action == ActionType.PRESERVE:
                applied.append(
                    AppliedOperation(
                        op_id=op.op_id,
                        label=op.target.label,
                        action=op.action.value,
                        mode="passthrough",
                        details={"notes": "Preserved without modification."},
                    )
                )
                continue

            wet = working.copy()
            gain_db = _resolve_gain_db(op)
            gain_lin = _db_to_linear(gain_db)

            if op.target.freq_band_hz is not None:
                wet = _apply_band_gain(wet, op.target.freq_band_hz, gain_lin, buffer.sample_rate_hz)
            elif abs(gain_db) > 1e-4:
                wet = wet * np.float32(gain_lin)

            if op.parameters.high_pass_hz is not None:
                hp_sos = signal.butter(
                    2,
                    op.parameters.high_pass_hz / (buffer.sample_rate_hz / 2.0),
                    btype="highpass",
                    output="sos",
                )
                wet = _apply_sos(wet, hp_sos)

            if op.parameters.low_pass_hz is not None:
                lp_sos = signal.butter(
                    2,
                    op.parameters.low_pass_hz / (buffer.sample_rate_hz / 2.0),
                    btype="lowpass",
                    output="sos",
                )
                wet = _apply_sos(wet, lp_sos)

            for eq_band in op.parameters.eq_bands:
                wet = _apply_eq_band(wet, eq_band, buffer.sample_rate_hz)

            if op.parameters.compression is not None:
                wet = _apply_compression(wet, op.parameters.compression, buffer.sample_rate_hz)

            mask = _build_time_mask(
                working.shape[1],
                buffer.sample_rate_hz,
                op.target.time_ranges,
                op.parameters.fade_ms,
            )
            blend = mask * np.float32(op.parameters.dry_wet)
            working = working * (1.0 - blend[np.newaxis, :]) + wet * blend[np.newaxis, :]

            applied.append(
                AppliedOperation(
                    op_id=op.op_id,
                    label=op.target.label,
                    action=op.action.value,
                    mode="band_dsp" if op.target.freq_band_hz else "fullband_dsp",
                    details={
                        "gain_db": round(gain_db, 2),
                        "dry_wet": op.parameters.dry_wet,
                        "fade_ms": op.parameters.fade_ms,
                        "time_ranges_count": len(op.target.time_ranges) if op.target.time_ranges else 0,
                        "freq_band_hz": (
                            [op.target.freq_band_hz.low_hz, op.target.freq_band_hz.high_hz]
                            if op.target.freq_band_hz
                            else None
                        ),
                        "eq_bands_count": len(op.parameters.eq_bands),
                        "compression_applied": op.parameters.compression is not None,
                    },
                )
            )

        if not np.isfinite(working).all():
            raise TransformationError(
                "DSP pipeline produced non-finite (NaN/Inf) samples.",
                code="NON_FINITE_DSP_OUTPUT",
            )

        # Resample to canonical 44.1 kHz BEFORE final LUFS normalization and limiting
        # so resampling Gibbs ringing cannot overshoot the limiter ceiling.
        out_sr = buffer.sample_rate_hz
        if out_sr != CANONICAL_OUTPUT_SR:
            resampled = [
                soxr.resample(working[ch], out_sr, CANONICAL_OUTPUT_SR, quality="HQ")
                for ch in range(working.shape[0])
            ]
            working = np.ascontiguousarray(np.vstack(resampled), dtype=np.float32)
            out_sr = CANONICAL_OUTPUT_SR
            warnings.append(f"Resampled output to canonical {CANONICAL_OUTPUT_SR} Hz before limiting.")

        if plan.mastering.normalize_lufs is not None:
            working, lufs_warning = _apply_loudness_normalization(
                working, out_sr, plan.mastering.normalize_lufs
            )
            if lufs_warning:
                warnings.append(lufs_warning)

        ceiling = min(plan.mastering.limiter_ceiling_dbfs, plan.preservation.true_peak_ceiling_dbfs)
        if plan.mastering.enable_limiter:
            working, engaged = _apply_safe_limiter(
                working, ceiling, sample_rate_hz=out_sr
            )
            if engaged:
                warnings.append(
                    f"Dynamic stereo-linked limiter engaged to keep true peak <= {ceiling:.2f} dBFS."
                )
        elif float(np.max(np.abs(working))) > 1.0:
            warnings.append(
                "Limiter disabled and signal exceeds 0 dBFS; PCM_16 export will hard-clip peaks."
            )

        out_buffer = AudioBuffer(
            samples=np.ascontiguousarray(working, dtype=np.float32),
            sample_rate_hz=out_sr,
            channel_layout=buffer.channel_layout,
        )
        size_bytes = save_audio_buffer(out_buffer, output_path, subtype="PCM_16")

        return TransformResult(
            output_path=output_path,
            sample_rate_hz=out_buffer.sample_rate_hz,
            channels=out_buffer.channels,
            frame_count=out_buffer.frame_count,
            duration_seconds=out_buffer.duration_seconds,
            bit_depth=16,
            size_bytes=size_bytes,
            execution_mode=execution_mode,
            applied_operations=applied,
            warnings=warnings,
        )
