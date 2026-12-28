import math
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
from scipy import signal

from serein.audio.io import load_audio_buffer
from serein.domain.audio import AudioBuffer
from serein.domain.evaluation import (
    CheckStatus,
    EvaluationCheck,
    OperationDelta,
    SemanticEvaluation,
    SignalIntegrityReport,
    SignalMetrics,
)
from serein.domain.plan import ActionType, TransformationPlan

CLIP_THRESHOLD = 0.9999
SILENCE_RMS_DBFS = -60.0
SILENCE_WINDOW_SECONDS = 0.2
TRUE_PEAK_CHUNK_FRAMES = 65536
TRUE_PEAK_OVERLAP_FRAMES = 64


def _to_dbfs(linear: float) -> float | None:
    if not math.isfinite(linear) or linear <= 0.0:
        return None
    return round(max(-120.0, 20.0 * math.log10(linear)), 2)


def _rms_linear(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


def _integrated_lufs(samples: np.ndarray, sample_rate_hz: int) -> float | None:
    if samples.shape[1] < int(0.4 * sample_rate_hz):
        return None
    meter = pyln.Meter(sample_rate_hz)
    data = samples.T.astype(np.float64)
    if samples.shape[0] == 1:
        data = data[:, 0]
    try:
        lufs = float(meter.integrated_loudness(data))
    except Exception:
        return None
    if not math.isfinite(lufs) or lufs <= -70.0:
        return None
    return round(lufs, 2)


def _estimate_true_peak_dbfs(samples: np.ndarray) -> float | None:
    channels, frames = samples.shape
    if frames == 0:
        return None
    if frames < 8:
        return _to_dbfs(float(np.max(np.abs(samples))))

    max_tp = 0.0
    for start in range(0, frames, TRUE_PEAK_CHUNK_FRAMES):
        end = min(frames, start + TRUE_PEAK_CHUNK_FRAMES)
        pad_l = min(TRUE_PEAK_OVERLAP_FRAMES, start)
        pad_r = min(TRUE_PEAK_OVERLAP_FRAMES, frames - end)
        seg = samples[:, start - pad_l : end + pad_r].astype(np.float64)
        up = signal.resample_poly(seg, up=4, down=1, axis=1)
        trim_l = pad_l * 4
        trim_len = (end - start) * 4
        tp = float(np.max(np.abs(up[:, trim_l : trim_l + trim_len])))
        if tp > max_tp:
            max_tp = tp
    return _to_dbfs(max_tp)


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 2 or b.size < 2:
        return None
    a_flat = a.reshape(-1).astype(np.float64)
    b_flat = b.reshape(-1).astype(np.float64)
    a_std = float(np.std(a_flat))
    b_std = float(np.std(b_flat))
    if a_std < 1e-9 or b_std < 1e-9:
        return None
    corr = float(np.corrcoef(a_flat, b_flat)[0, 1])
    if not math.isfinite(corr):
        return None
    return round(corr, 4)


def _band_slice(samples: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    nyquist = sr / 2.0
    high = min(high_hz, nyquist * 0.99)
    low = max(10.0, low_hz)
    if high <= low or samples.shape[1] < 32:
        return samples
    sos = signal.butter(2, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
    out = np.empty_like(samples, dtype=np.float32)
    for ch in range(samples.shape[0]):
        out[ch] = signal.sosfiltfilt(sos, samples[ch].astype(np.float64)).astype(np.float32)
    return out


def _detect_unexpected_silence_windows(src: np.ndarray, out: np.ndarray, sr: int) -> int:
    win = max(1, int(round(SILENCE_WINDOW_SECONDS * sr)))
    n_frames = min(src.shape[1], out.shape[1])
    if n_frames < win:
        return 0
    drops = 0
    for start in range(0, n_frames - win + 1, win):
        s_rms = _to_dbfs(_rms_linear(src[:, start : start + win]))
        o_rms = _to_dbfs(_rms_linear(out[:, start : start + win]))
        if s_rms is not None and s_rms > -40.0 and (o_rms is None or o_rms < SILENCE_RMS_DBFS):
            drops += 1
    return drops


def evaluate_audio_buffers(
    source: AudioBuffer,
    output: AudioBuffer,
    *,
    plan: TransformationPlan | None = None,
    execution_mode: str = "dsp_fallback",
    expected_sample_rate_hz: int | None = None,
    stems: dict[str, AudioBuffer] | None = None,
    residual: AudioBuffer | None = None,
) -> SignalIntegrityReport:
    """Run deterministic signal-integrity checks on an output buffer vs its source."""
    checks: list[EvaluationCheck] = []
    src_s = source.samples
    out_s = output.samples

    nan_count = int(np.isnan(out_s).sum())
    inf_count = int(np.isinf(out_s).sum())
    finite_ok = nan_count == 0 and inf_count == 0
    checks.append(
        EvaluationCheck(
            name="finite_samples",
            status="pass" if finite_ok else "fail",
            message="All output samples are finite." if finite_ok else "Output contains NaN or Inf samples.",
            measured={"nan_count": nan_count, "inf_count": inf_count},
        )
    )

    target_sr = expected_sample_rate_hz if expected_sample_rate_hz is not None else source.sample_rate_hz
    sr_ok = output.sample_rate_hz == target_sr
    checks.append(
        EvaluationCheck(
            name="sample_rate_consistency",
            status="pass" if sr_ok else "fail",
            message=(
                "Sample rate matches expected rate."
                if sr_ok
                else f"Output sample rate ({output.sample_rate_hz} Hz) differs from expected ({target_sr} Hz)."
            ),
            measured={
                "input_sample_rate_hz": source.sample_rate_hz,
                "expected_sample_rate_hz": target_sr,
                "output_sample_rate_hz": output.sample_rate_hz,
            },
        )
    )

    ch_ok = source.channels == output.channels
    checks.append(
        EvaluationCheck(
            name="channel_consistency",
            status="pass" if ch_ok else "fail",
            message="Channel count matches source." if ch_ok else "Output channel count differs from source.",
            measured={"input_channels": source.channels, "output_channels": output.channels},
        )
    )

    dur_delta_ms = round(abs(output.duration_seconds - source.duration_seconds) * 1000.0, 3)
    dur_status: CheckStatus = "pass" if dur_delta_ms <= 2.0 else ("warn" if dur_delta_ms <= 20.0 else "fail")
    checks.append(
        EvaluationCheck(
            name="duration_preservation",
            status=dur_status,
            message=f"Duration delta is {dur_delta_ms:.3f} ms.",
            measured={
                "input_duration_seconds": round(source.duration_seconds, 6),
                "output_duration_seconds": round(output.duration_seconds, 6),
                "duration_delta_ms": dur_delta_ms,
            },
        )
    )

    # Guard numeric stats if output has NaN/Inf so the evaluator itself never crashes.
    if finite_ok:
        clipped_samples = int((np.abs(out_s) >= CLIP_THRESHOLD).sum())
        out_peak_lin = float(np.max(np.abs(out_s)))
        out_rms_lin = _rms_linear(out_s)
        out_peak_dbfs = _to_dbfs(out_peak_lin)
        out_true_peak_dbfs = _estimate_true_peak_dbfs(out_s)
        out_rms_dbfs = _to_dbfs(out_rms_lin)
        # Worst-case per-channel DC offset so opposite-polarity L/R bias never cancels to 0.
        per_channel_dc = np.abs(np.mean(out_s.astype(np.float64), axis=1))
        out_dc_offset = round(float(np.max(per_channel_dc)), 6)
        out_crest_db = (
            round(out_peak_dbfs - out_rms_dbfs, 2)
            if out_peak_dbfs is not None and out_rms_dbfs is not None
            else None
        )
        out_lufs = _integrated_lufs(out_s, output.sample_rate_hz)
    else:
        clipped_samples = 0
        out_peak_dbfs = None
        out_true_peak_dbfs = None
        out_rms_dbfs = None
        out_dc_offset = 0.0
        out_crest_db = None
        out_lufs = None

    in_peak_dbfs = _to_dbfs(float(np.max(np.abs(src_s)))) if np.isfinite(src_s).all() else None
    in_rms_dbfs = _to_dbfs(_rms_linear(src_s)) if np.isfinite(src_s).all() else None
    in_lufs = _integrated_lufs(src_s, source.sample_rate_hz) if np.isfinite(src_s).all() else None
    lufs_delta = (
        round(out_lufs - in_lufs, 2)
        if in_lufs is not None and out_lufs is not None
        else None
    )

    if not finite_ok:
        clip_status: CheckStatus = "fail"
        clip_msg = "Skipped clipping pass check due to non-finite samples."
    elif clipped_samples > 5 or (out_true_peak_dbfs is not None and out_true_peak_dbfs > 0.0):
        clip_status = "fail"
        clip_msg = f"Clipping detected ({clipped_samples} samples; true peak {out_true_peak_dbfs} dBFS)."
    elif clipped_samples > 0:
        clip_status = "warn"
        clip_msg = f"Minor near-full-scale peaks detected ({clipped_samples} samples)."
    else:
        clip_status = "pass"
        clip_msg = "No clipped samples detected."
    checks.append(
        EvaluationCheck(
            name="clipping_detection",
            status=clip_status,
            message=clip_msg,
            measured={
                "clipped_samples": clipped_samples,
                "output_peak_dbfs": out_peak_dbfs,
                "output_true_peak_dbfs": out_true_peak_dbfs,
            },
        )
    )

    if finite_ok:
        max_drift = plan.preservation.max_loudness_drift_lufs if plan else 2.0
        loud_status: CheckStatus = "pass"
        loud_msg = "Peak, DC offset, and loudness metrics within bounds."
        if abs(out_dc_offset) >= 0.005:
            loud_status = "warn"
            loud_msg = f"Noticeable DC offset detected ({out_dc_offset})."
        elif lufs_delta is not None and abs(lufs_delta) > max_drift:
            loud_status = "warn"
            loud_msg = f"Loudness shifted by {lufs_delta:+.2f} LUFS (threshold ±{max_drift:.2f} LUFS)."
        checks.append(
            EvaluationCheck(
                name="loudness_and_peak",
                status=loud_status,
                message=loud_msg,
                measured={
                    "input_lufs": in_lufs,
                    "output_lufs": out_lufs,
                    "lufs_delta": lufs_delta,
                    "output_dc_offset": out_dc_offset,
                    "output_crest_factor_db": out_crest_db,
                },
            )
        )

        # Silence detection
        in_active = in_rms_dbfs is not None and in_rms_dbfs > -50.0
        out_silent = out_rms_dbfs is None or out_rms_dbfs < SILENCE_RMS_DBFS
        drop_windows = _detect_unexpected_silence_windows(src_s, out_s, source.sample_rate_hz) if ch_ok and sr_ok else 0
        if in_active and out_silent:
            sil_status: CheckStatus = "fail"
            sil_msg = "Output is effectively silent despite active input."
        elif drop_windows > 0:
            sil_status = "warn"
            sil_msg = f"Detected {drop_windows} window(s) dropping to silence relative to active input."
        else:
            sil_status = "pass"
            sil_msg = "No unintended silence drop-outs detected."
        checks.append(
            EvaluationCheck(
                name="silence_detection",
                status=sil_status,
                message=sil_msg,
                measured={"output_rms_dbfs": out_rms_dbfs, "dropped_windows": drop_windows},
            )
        )

    # Optional stem reconstruction check (never skip mismatched stem or residual shapes).
    recon_max_err: float | None = None
    recon_energy_ratio: float | None = None
    if stems is not None and residual is not None and finite_ok:
        mismatches: list[dict[str, object]] = []
        if (
            residual.samples.shape != src_s.shape
            or residual.sample_rate_hz != source.sample_rate_hz
        ):
            mismatches.append(
                {
                    "component": "residual",
                    "expected_shape": list(src_s.shape),
                    "actual_shape": list(residual.samples.shape),
                    "expected_sample_rate_hz": source.sample_rate_hz,
                    "actual_sample_rate_hz": residual.sample_rate_hz,
                }
            )
        for label, buf in stems.items():
            if buf.samples.shape != src_s.shape or buf.sample_rate_hz != source.sample_rate_hz:
                mismatches.append(
                    {
                        "component": label,
                        "expected_shape": list(src_s.shape),
                        "actual_shape": list(buf.samples.shape),
                        "expected_sample_rate_hz": source.sample_rate_hz,
                        "actual_sample_rate_hz": buf.sample_rate_hz,
                    }
                )

        if mismatches:
            checks.append(
                EvaluationCheck(
                    name="reconstruction_integrity",
                    status="fail",
                    message="Stem or residual dimensions/sample rate do not match source.",
                    measured={"mismatches": mismatches},
                )
            )
        else:
            total = residual.samples.astype(np.float64).copy()
            for buf in stems.values():
                total += buf.samples.astype(np.float64)
            diff = src_s.astype(np.float64) - total
            recon_max_err = round(float(np.max(np.abs(diff))), 6)
            src_energy = float(np.sum(src_s.astype(np.float64) ** 2))
            diff_energy = float(np.sum(diff ** 2))
            recon_energy_ratio = round(diff_energy / src_energy, 8) if src_energy > 0 else 0.0
            recon_ok = recon_max_err <= 1e-4
            checks.append(
                EvaluationCheck(
                    name="reconstruction_integrity",
                    status="pass" if recon_ok else "warn",
                    message=(
                        "Stems + residual reconstruct source accurately."
                        if recon_ok
                        else f"Reconstruction residual error is {recon_max_err}."
                    ),
                    measured={
                        "max_abs_err": recon_max_err,
                        "energy_error_ratio": recon_energy_ratio,
                    },
                )
            )

    # Resolve effective operations so skipped conflicting ops are excluded from checks/deltas.
    resolved_ops = plan.resolve_operations()[0] if plan is not None else []
    same_grid = sr_ok and ch_ok and source.sample_rate_hz == output.sample_rate_hz

    # Residual preservation over untouched time regions
    residual_corr: float | None = None
    residual_rms_delta: float | None = None
    if finite_ok and same_grid and plan is not None:
        n_frames = min(src_s.shape[1], out_s.shape[1])
        touched = np.zeros(n_frames, dtype=bool)
        has_full_span = False
        for op in resolved_ops:
            if op.action == ActionType.PRESERVE:
                continue
            if op.target.time_ranges is None:
                has_full_span = True
                break
            for span in op.target.time_ranges:
                s0 = max(0, min(n_frames, int(round(span.start_s * source.sample_rate_hz))))
                s1 = max(s0, min(n_frames, int(round(span.end_s * source.sample_rate_hz))))
                touched[s0:s1] = True
        if not has_full_span and np.any(~touched):
            src_untouched = src_s[:, :n_frames][:, ~touched]
            out_untouched = out_s[:, :n_frames][:, ~touched]
            residual_corr = _pearson_corr(src_untouched, out_untouched)
            r_in = _to_dbfs(_rms_linear(src_untouched))
            r_out = _to_dbfs(_rms_linear(out_untouched))
            if r_in is not None and r_out is not None:
                residual_rms_delta = round(r_out - r_in, 2)
            res_status: CheckStatus = (
                "pass" if (residual_corr is None or residual_corr >= 0.9) else "warn"
            )
            checks.append(
                EvaluationCheck(
                    name="residual_preservation",
                    status=res_status,
                    message="Checked untouched time regions outside targeted operations.",
                    measured={
                        "residual_correlation": residual_corr,
                        "residual_rms_delta_db": residual_rms_delta,
                    },
                )
            )

    # Measurable energy deltas per effective (resolved) operation.
    # Filter the full contiguous signal BEFORE masking disjoint spans to avoid splice artifacts.
    operation_deltas: list[OperationDelta] = []
    if finite_ok and same_grid and plan is not None:
        n_frames = min(src_s.shape[1], out_s.shape[1])
        for op in resolved_ops:
            src_work = src_s[:, :n_frames]
            out_work = out_s[:, :n_frames]
            scope = "time_ranges" if op.target.time_ranges is not None else "full_recording"

            if op.target.freq_band_hz is not None and src_work.shape[1] >= 32:
                src_work = _band_slice(
                    src_work,
                    source.sample_rate_hz,
                    op.target.freq_band_hz.low_hz,
                    op.target.freq_band_hz.high_hz,
                )
                out_work = _band_slice(
                    out_work,
                    output.sample_rate_hz,
                    op.target.freq_band_hz.low_hz,
                    op.target.freq_band_hz.high_hz,
                )
                scope = f"{scope}+freq_band"

            if op.target.time_ranges is not None:
                mask = np.zeros(n_frames, dtype=bool)
                for span in op.target.time_ranges:
                    s0 = max(0, min(n_frames, int(round(span.start_s * source.sample_rate_hz))))
                    s1 = max(s0, min(n_frames, int(round(span.end_s * source.sample_rate_hz))))
                    mask[s0:s1] = True
                src_seg = src_work[:, mask]
                out_seg = out_work[:, mask]
            else:
                src_seg = src_work
                out_seg = out_work

            in_db = _to_dbfs(_rms_linear(src_seg))
            out_db = _to_dbfs(_rms_linear(out_seg))
            delta_db = round(out_db - in_db, 2) if in_db is not None and out_db is not None else None
            operation_deltas.append(
                OperationDelta(
                    op_id=op.op_id,
                    label=op.target.label,
                    action=op.action.value,
                    input_rms_dbfs=in_db,
                    output_rms_dbfs=out_db,
                    rms_delta_db=delta_db,
                    scope=scope,
                )
            )

    statuses = {chk.status for chk in checks}
    overall: CheckStatus = "fail" if "fail" in statuses else ("warn" if "warn" in statuses else "pass")

    metrics = SignalMetrics(
        input_duration_seconds=round(source.duration_seconds, 6),
        output_duration_seconds=round(output.duration_seconds, 6),
        duration_delta_ms=dur_delta_ms,
        input_sample_rate_hz=source.sample_rate_hz,
        output_sample_rate_hz=output.sample_rate_hz,
        input_channels=source.channels,
        output_channels=output.channels,
        nan_count=nan_count,
        inf_count=inf_count,
        clipped_samples=clipped_samples,
        input_peak_dbfs=in_peak_dbfs,
        output_peak_dbfs=out_peak_dbfs,
        output_true_peak_dbfs=out_true_peak_dbfs,
        input_rms_dbfs=in_rms_dbfs,
        output_rms_dbfs=out_rms_dbfs,
        output_crest_factor_db=out_crest_db,
        output_dc_offset=out_dc_offset,
        input_lufs=in_lufs,
        output_lufs=out_lufs,
        lufs_delta=lufs_delta,
        reconstruction_max_abs_err=recon_max_err,
        reconstruction_energy_ratio=recon_energy_ratio,
        residual_correlation=residual_corr,
        residual_rms_delta_db=residual_rms_delta,
    )

    return SignalIntegrityReport(
        overall_status=overall,
        execution_mode=execution_mode,
        metrics=metrics,
        checks=checks,
        operation_deltas=operation_deltas,
        semantic_evaluation=SemanticEvaluation(status="not_evaluated"),
    )


def evaluate_audio_files(
    source_path: Path,
    output_path: Path,
    *,
    plan: TransformationPlan | None = None,
    execution_mode: str = "dsp_fallback",
    expected_sample_rate_hz: int | None = None,
) -> SignalIntegrityReport:
    """Convenience wrapper loading source and output WAVs before running evaluation."""
    source_buf = load_audio_buffer(source_path, read_only=True)
    output_buf = load_audio_buffer(output_path, read_only=True)
    return evaluate_audio_buffers(
        source_buf,
        output_buf,
        plan=plan,
        execution_mode=execution_mode,
        expected_sample_rate_hz=expected_sample_rate_hz,
    )
