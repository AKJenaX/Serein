"""Bounded-memory CPU acoustic profiling engine implementing AudioAnalysisEngine.

Methodology & limitations:
- Time-domain energy features (frame RMS, energy progression, peak amplitude, silence
  regions) are computed across all channels using multichannel power averaging so
  opposite-polarity (anti-phase) stereo never cancels to false silence.
- Spectral features and mel previews use incoherent channel-averaged power spectra
  (|X_c|^2 averaged across channels), preserving stereo energy without altering the
  stored waveform. Zero-crossing rate is averaged across channels.
- STFT runs in bounded time chunks (default 512 frames/chunk) so peak memory stays
  independent of recording duration. Spectral flux and Acoustic Complexity Index (ACI)
  carry boundary spectra across chunks for exact continuity.
- Frequency-band distribution covers 20 Hz to Nyquist; energy below 20 Hz (e.g., DC /
  infrasonic rumble) is intentionally unbinned, so sums can be < 1.0 when sub-20 Hz
  content dominates.
- Normalized Shannon spectral entropy is scale-invariant (measures spectral flatness,
  not loudness), so very quiet signals with structured spectra can still report low
  entropy.
- ACI applies a relative and absolute magnitude floor (`max(1e-6 * num_frames,
  1e-3 * max(bin_sums))`, i.e., within 60 dB of the peak bin and >= -120 dB mean
  magnitude) so floating-point leakage bins do not inflate stationary tones. This is a
  relative spectral modulation index; no ecological interpretation is claimed beyond
  what the formula supports.
"""

import math
import time
from datetime import datetime, timezone

import numpy as np
import pyloudnorm as pyln
from scipy import signal

from serein.audio.engines.base import AnalysisOptions, AudioAnalysisResult
from serein.audio.io import load_audio_ref
from serein.core.exceptions import AnalysisError
from serein.domain.analysis import (
    AcousticAnalysisRequest,
    AcousticFeature,
    AcousticProfile,
    AcousticSummary,
    AnalysisMetadata,
    FeatureMeta,
    FeatureSummary,
    MelSpectrogramPreview,
    SilenceRegion,
)
from serein.domain.audio import AudioBuffer, AudioRef
from serein.storage.base import StorageBackend

ENGINE_NAME = "serein-scipy-acoustic"
ENGINE_VERSION = "1.1.0"

DEFAULT_CHUNK_FRAMES = 512
MAX_ANALYSIS_FRAMES = 150_000  # ~29 min @ 44.1 kHz, hop=512; CPU/latency safety cap
MAX_CHUNK_WORK_BYTES = 64 * 1024 * 1024  # 64 MiB cap per STFT working chunk
ACI_ABS_MEAN_MAG_FLOOR = 1e-5  # Excludes sub-16-bit (-96 dBFS) near-silence even with coherent FFT gain
ACI_REL_PEAK_RATIO = 1e-3  # -60 dB relative to strongest cumulative frequency bin

FREQ_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub_bass", 20.0, 60.0),
    ("bass", 60.0, 250.0),
    ("low_mid", 250.0, 500.0),
    ("mid", 500.0, 2000.0),
    ("high_mid", 2000.0, 4000.0),
    ("presence", 4000.0, 6000.0),
    ("brilliance", 6000.0, 24000.0),
)


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(
    sample_rate_hz: int, n_fft: int, n_mels: int, fmin: float = 20.0
) -> tuple[np.ndarray, np.ndarray]:
    fmax = sample_rate_hz / 2.0
    mel_points = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate_hz)

    fb = np.zeros((n_mels, fft_freqs.size), dtype=np.float64)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up = (fft_freqs - f_left) / max(1e-9, f_center - f_left)
        down = (f_right - fft_freqs) / max(1e-9, f_right - f_center)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
        norm = 2.0 / max(1e-9, f_right - f_left)
        fb[m] *= norm
        # Fallback for coarse FFT resolutions (e.g., n_fft=256 at 44.1/48 kHz) where a
        # narrow low-frequency mel triangle falls strictly between two FFT bins.
        if np.sum(fb[m]) <= 0.0:
            nearest_bin = int(np.argmin(np.abs(fft_freqs - f_center)))
            fb[m, nearest_bin] = norm

    return fb, hz_points[1:-1]


def _to_dbfs(linear: float) -> float | None:
    if not math.isfinite(linear) or linear <= 0.0:
        return None
    return round(max(-120.0, 20.0 * math.log10(linear)), 2)


def _summarize(values: np.ndarray) -> FeatureSummary:
    if values.size == 0:
        return FeatureSummary()
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return FeatureSummary()
    return FeatureSummary(
        mean=round(float(np.mean(finite)), 4),
        min=round(float(np.min(finite)), 4),
        max=round(float(np.max(finite)), 4),
        p90=round(float(np.percentile(finite, 90)), 4),
    )


def _downsample_series(
    timestamps: np.ndarray, values: np.ndarray, max_bins: int
) -> tuple[list[float], list[float], bool]:
    n = values.size
    if n <= max_bins:
        return (
            [round(float(t), 4) for t in timestamps],
            [round(float(v), 4) for v in values],
            False,
        )
    edges = np.linspace(0, n, max_bins + 1, dtype=int)
    ds_t = [round(float(np.mean(timestamps[edges[i] : edges[i + 1]])), 4) for i in range(max_bins)]
    ds_v = [round(float(np.mean(values[edges[i] : edges[i + 1]])), 4) for i in range(max_bins)]
    return ds_t, ds_v, True


def _compute_num_frames(total_samples: int, n_fft: int, hop_length: int) -> int:
    if total_samples <= n_fft:
        return 1
    return 1 + int(math.ceil((total_samples - n_fft) / hop_length))


def _slice_chunk_frames(
    samples: np.ndarray,
    frame_start: int,
    chunk_len: int,
    n_fft: int,
    hop_length: int,
) -> np.ndarray:
    """Build strided (channels, chunk_len, n_fft) view with zero-padding only on the tail chunk."""
    channels, total_samples = samples.shape
    sample_start = frame_start * hop_length
    needed_end = sample_start + (chunk_len - 1) * hop_length + n_fft
    raw_end = min(total_samples, needed_end)
    segment = samples[:, sample_start:raw_end]
    if raw_end < needed_end:
        pad_width = needed_end - raw_end
        segment = np.pad(segment, ((0, 0), (0, pad_width)), mode="constant")
    else:
        segment = np.ascontiguousarray(segment)
    # sliding_window_view over axis=1 returns (channels, window_count, n_fft)
    views = np.lib.stride_tricks.sliding_window_view(segment, n_fft, axis=1)
    return views[:, ::hop_length, :][:, :chunk_len, :]


def _detect_silence_regions(
    rms_dbfs: np.ndarray,
    timestamps: np.ndarray,
    hop_seconds: float,
    duration_seconds: float,
    threshold_dbfs: float,
    min_duration_s: float,
) -> tuple[list[SilenceRegion], float]:
    silent_mask = rms_dbfs < threshold_dbfs
    if silent_mask.size == 0:
        return [], 0.0

    regions: list[SilenceRegion] = []
    start_idx: int | None = None
    for i, is_silent in enumerate(silent_mask):
        if is_silent and start_idx is None:
            start_idx = i
        elif not is_silent and start_idx is not None:
            t0 = max(0.0, float(timestamps[start_idx]) - hop_seconds * 0.5)
            t1 = min(duration_seconds, float(timestamps[i - 1]) + hop_seconds * 0.5)
            dur = t1 - t0
            if dur >= min_duration_s:
                seg_mean = float(np.mean(rms_dbfs[start_idx:i]))
                regions.append(
                    SilenceRegion(
                        start_s=round(t0, 3),
                        end_s=round(t1, 3),
                        duration_seconds=round(dur, 3),
                        mean_rms_dbfs=round(max(-120.0, seg_mean), 2),
                    )
                )
            start_idx = None

    if start_idx is not None:
        t0 = max(0.0, float(timestamps[start_idx]) - hop_seconds * 0.5)
        t1 = duration_seconds
        dur = t1 - t0
        if dur >= min_duration_s:
            seg_mean = float(np.mean(rms_dbfs[start_idx:]))
            regions.append(
                SilenceRegion(
                    start_s=round(t0, 3),
                    end_s=round(t1, 3),
                    duration_seconds=round(dur, 3),
                    mean_rms_dbfs=round(max(-120.0, seg_mean), 2),
                )
            )

    ratio = float(np.mean(silent_mask))
    return regions, round(ratio, 4)


def _integrated_lufs(samples: np.ndarray, sample_rate_hz: int) -> float | None:
    if samples.shape[1] < int(0.4 * sample_rate_hz):
        return None
    meter = pyln.Meter(sample_rate_hz)
    # Pass float32 view transposed without upfront float64 whole-buffer copy.
    data = samples.T if samples.shape[0] > 1 else samples[0]
    try:
        val = float(meter.integrated_loudness(data))
    except Exception:
        return None
    if not math.isfinite(val) or val <= -70.0:
        return None
    return round(val, 2)


class ScipyAcousticAnalysisEngine:
    """Bounded-memory vectorized CPU acoustic profiling engine."""

    def __init__(
        self,
        storage: StorageBackend | None = None,
        *,
        max_frame_bins: int = 240,
        spectrogram_n_mels: int = 64,
        spectrogram_max_frames: int = 300,
        chunk_frames: int = DEFAULT_CHUNK_FRAMES,
        max_analysis_frames: int = MAX_ANALYSIS_FRAMES,
    ) -> None:
        if chunk_frames < 1:
            raise ValueError("chunk_frames must be >= 1.")
        self._storage = storage
        self._max_frame_bins = max_frame_bins
        self._spectrogram_n_mels = spectrogram_n_mels
        self._spectrogram_max_frames = spectrogram_max_frames
        self._chunk_frames = chunk_frames
        self._max_analysis_frames = max_analysis_frames

    def analyze(
        self, audio: AudioRef, options: AnalysisOptions | None = None
    ) -> AudioAnalysisResult:
        if self._storage is None:
            raise AnalysisError("StorageBackend is required to execute AudioAnalysisEngine.analyze().")
        buffer = load_audio_ref(self._storage, audio, read_only=True)
        opts = options or AnalysisOptions()
        req = AcousticAnalysisRequest(
            n_fft=opts.n_fft,
            hop_length=opts.hop_length,
            generate_spectrogram=opts.generate_spectrogram,
        )
        profile, _mel = self.analyze_buffer(buffer, audio.recording_id, req)
        return AudioAnalysisResult(
            engine_name=ENGINE_NAME,
            engine_version=ENGINE_VERSION,
            profile=profile.model_dump(mode="json"),
        )

    def analyze_buffer(
        self,
        buffer: AudioBuffer,
        recording_id: str,
        request: AcousticAnalysisRequest | None = None,
    ) -> tuple[AcousticProfile, MelSpectrogramPreview | None]:
        """Compute full acoustic profile and optional compact mel spectrogram preview."""
        if buffer.frame_count <= 0:
            raise AnalysisError("Cannot analyze an empty audio buffer.", code="EMPTY_AUDIO")
        if not np.isfinite(buffer.samples).all():
            raise AnalysisError(
                "Cannot analyze audio containing NaN or Inf samples.",
                code="NON_FINITE_AUDIO",
            )

        started = time.perf_counter()
        req = request or AcousticAnalysisRequest()
        sr = buffer.sample_rate_hz
        samples = buffer.samples
        channels = buffer.channels
        duration = buffer.duration_seconds

        n_fft = min(req.n_fft, max(256, 2 ** int(math.floor(math.log2(max(256, buffer.frame_count))))))
        hop_length = min(req.hop_length, n_fft)
        overlap_ratio = round(1.0 - (hop_length / n_fft), 4)
        num_frames = _compute_num_frames(buffer.frame_count, n_fft, hop_length)

        if num_frames > self._max_analysis_frames:
            raise AnalysisError(
                f"Requested STFT settings produce {num_frames} frames, exceeding the budget of "
                f"{self._max_analysis_frames}. Increase hop_length or trim the recording.",
                code="ANALYSIS_BUDGET_EXCEEDED",
                status_code=422,
                details={"num_frames": num_frames, "max_frames": self._max_analysis_frames},
            )

        # Ensure per-chunk working float64 STFT matrices stay bounded below MAX_CHUNK_WORK_BYTES.
        n_bins = n_fft // 2 + 1
        bytes_per_frame = max(1, channels * n_bins * 8 * 3)
        effective_chunk = max(1, min(self._chunk_frames, MAX_CHUNK_WORK_BYTES // bytes_per_frame))

        # Global channel-aware summaries (chunked accumulation avoids duplicating full buffer).
        peak_amp = 0.0
        sum_sq = 0.0
        channel_sums = np.zeros(channels, dtype=np.float64)
        stat_step = 65536
        for s0 in range(0, buffer.frame_count, stat_step):
            blk = samples[:, s0 : s0 + stat_step]
            blk_peak = float(np.max(np.abs(blk)))
            if blk_peak > peak_amp:
                peak_amp = blk_peak
            blk64 = blk.astype(np.float64)
            sum_sq += float(np.sum(blk64 * blk64))
            channel_sums += np.sum(blk64, axis=1)

        rms_global = math.sqrt(sum_sq / (channels * buffer.frame_count))
        peak_dbfs = _to_dbfs(peak_amp)
        rms_dbfs_global = _to_dbfs(rms_global)
        crest_db = (
            round(peak_dbfs - rms_dbfs_global, 2)
            if peak_dbfs is not None and rms_dbfs_global is not None
            else None
        )
        dc_offset = round(float(np.max(np.abs(channel_sums / buffer.frame_count))), 6)
        lufs = _integrated_lufs(samples, sr)

        stereo_corr: float | None = None
        if channels == 2:
            l_mean = channel_sums[0] / buffer.frame_count
            r_mean = channel_sums[1] / buffer.frame_count
            num = 0.0
            den_l = 0.0
            den_r = 0.0
            for s0 in range(0, buffer.frame_count, stat_step):
                lc = samples[0, s0 : s0 + stat_step].astype(np.float64) - l_mean
                rc = samples[1, s0 : s0 + stat_step].astype(np.float64) - r_mean
                num += float(np.sum(lc * rc))
                den_l += float(np.sum(lc * lc))
                den_r += float(np.sum(rc * rc))
            if den_l > 1e-18 and den_r > 1e-18:
                corr = num / math.sqrt(den_l * den_r)
                if math.isfinite(corr):
                    stereo_corr = round(max(-1.0, min(1.0, corr)), 4)

        channel_policy = (
            "stereo_incoherent_power_average" if channels == 2 else "mono_native"
        )

        # Compact 1D outputs across complete recording (~64 bytes/frame)
        timestamps = (np.arange(num_frames, dtype=np.float64) * hop_length + n_fft / 2.0) / sr
        timestamps = np.minimum(timestamps, duration)
        frame_rms = np.empty(num_frames, dtype=np.float64)
        frame_rms_dbfs = np.empty(num_frames, dtype=np.float64)
        frame_peak = np.empty(num_frames, dtype=np.float64)
        zcr = np.empty(num_frames, dtype=np.float64)
        centroid = np.empty(num_frames, dtype=np.float64)
        bandwidth = np.empty(num_frames, dtype=np.float64)
        rolloff = np.empty(num_frames, dtype=np.float64)
        flux = np.zeros(num_frames, dtype=np.float64)

        win = signal.get_window(req.window, n_fft, fftbins=True).astype(np.float64)
        win_norm = max(1e-12, float(np.sqrt(np.sum(win ** 2))))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

        # Streaming accumulators for global band distribution, entropy, and ACI
        power_sum_accum = np.zeros(n_bins, dtype=np.float64)
        mag_sum_accum = np.zeros(n_bins, dtype=np.float64)
        aci_diff_accum = np.zeros(n_bins, dtype=np.float64)
        prev_mag: np.ndarray | None = None
        prev_mag_unit: np.ndarray | None = None

        # Bounded mel accumulator (n_mels x out_frames)
        fb: np.ndarray | None = None
        mel_freqs: np.ndarray | None = None
        mel_bin_sums: np.ndarray | None = None
        mel_bin_counts: np.ndarray | None = None
        mel_time_sums: np.ndarray | None = None
        frame_to_mel_bin: np.ndarray | None = None
        out_mel_frames = 0
        if req.generate_spectrogram:
            fb, mel_freqs = _build_mel_filterbank(sr, n_fft, self._spectrogram_n_mels)
            out_mel_frames = min(num_frames, self._spectrogram_max_frames)
            mel_bin_sums = np.zeros((self._spectrogram_n_mels, out_mel_frames), dtype=np.float64)
            mel_bin_counts = np.zeros(out_mel_frames, dtype=np.int64)
            mel_time_sums = np.zeros(out_mel_frames, dtype=np.float64)
            if num_frames <= out_mel_frames:
                frame_to_mel_bin = np.arange(num_frames, dtype=np.int64)
            else:
                edges = np.linspace(0, num_frames, out_mel_frames + 1, dtype=np.int64)
                frame_to_mel_bin = np.empty(num_frames, dtype=np.int64)
                for b in range(out_mel_frames):
                    frame_to_mel_bin[edges[b] : edges[b + 1]] = b

        # Process bounded STFT chunks across the full recording.
        for c0 in range(0, num_frames, effective_chunk):
            c1 = min(num_frames, c0 + effective_chunk)
            clen = c1 - c0
            chunk_ch = _slice_chunk_frames(samples, c0, clen, n_fft, hop_length)  # (C, clen, n_fft)

            # Multichannel energy (never cancels anti-phase stereo)
            ch_rms_sq = np.mean(chunk_ch.astype(np.float64) ** 2, axis=(0, 2))
            c_rms = np.sqrt(ch_rms_sq)
            frame_rms[c0:c1] = c_rms
            frame_rms_dbfs[c0:c1] = np.where(
                c_rms > 0.0,
                np.maximum(-120.0, 20.0 * np.log10(np.maximum(c_rms, 1e-12))),
                -120.0,
            )
            frame_peak[c0:c1] = np.max(np.abs(chunk_ch), axis=(0, 2))

            # Per-channel ZCR averaged across channels
            signs = np.signbit(chunk_ch)
            zcr[c0:c1] = np.mean(signs[:, :, 1:] != signs[:, :, :-1], axis=(0, 2))

            # Incoherent channel-averaged power spectrum -> (clen, n_bins)
            power = np.zeros((clen, n_bins), dtype=np.float64)
            for ch_idx in range(channels):
                spec = np.fft.rfft(chunk_ch[ch_idx].astype(np.float64) * win[np.newaxis, :], axis=1)
                power += (spec.real ** 2 + spec.imag ** 2) / (win_norm ** 2)
            power /= float(channels)
            mag = np.sqrt(power)

            power_sum_accum += np.sum(power, axis=0)
            mag_sum_accum += np.sum(mag, axis=0)

            # ACI temporal absolute differences carried seamlessly across chunk boundary
            if prev_mag is not None:
                aci_diff_accum += np.abs(mag[0] - prev_mag)
            if clen > 1:
                aci_diff_accum += np.sum(np.abs(np.diff(mag, axis=0)), axis=0)
            prev_mag = mag[-1].copy()

            # Spectral centroid, bandwidth, rolloff
            mag_sum = np.sum(mag, axis=1)
            safe_mag_sum = np.where(mag_sum > 1e-12, mag_sum, 1.0)
            active_spec = mag_sum > 1e-12

            c_cent = np.where(active_spec, np.sum(mag * freqs[np.newaxis, :], axis=1) / safe_mag_sum, 0.0)
            centroid[c0:c1] = c_cent
            diff_sq = (freqs[np.newaxis, :] - c_cent[:, np.newaxis]) ** 2
            bandwidth[c0:c1] = np.where(
                active_spec,
                np.sqrt(np.maximum(0.0, np.sum(mag * diff_sq, axis=1) / safe_mag_sum)),
                0.0,
            )

            cum_energy = np.cumsum(power, axis=1)
            total_energy = cum_energy[:, -1]
            safe_total = np.where(total_energy > 1e-24, total_energy, 1.0)
            roll_indices = np.argmax(cum_energy >= (0.85 * safe_total)[:, np.newaxis], axis=1)
            rolloff[c0:c1] = np.where(total_energy > 1e-24, freqs[roll_indices], 0.0)

            # Spectral flux carried seamlessly across chunk boundary
            mag_l2 = np.linalg.norm(mag, axis=1, keepdims=True)
            mag_unit = np.where(mag_l2 > 1e-12, mag / np.where(mag_l2 > 1e-12, mag_l2, 1.0), 0.0)
            if prev_mag_unit is not None:
                pos0 = np.maximum(0.0, mag_unit[0] - prev_mag_unit)
                flux[c0] = float(np.sqrt(np.sum(pos0 ** 2)))
            if clen > 1:
                pos_diff = np.maximum(0.0, mag_unit[1:] - mag_unit[:-1])
                flux[c0 + 1 : c1] = np.sqrt(np.sum(pos_diff ** 2, axis=1))
            prev_mag_unit = mag_unit[-1].copy()

            # Streaming log-mel binning (keeps memory O(n_mels * out_mel_frames))
            if fb is not None and mel_bin_sums is not None and mel_bin_counts is not None and mel_time_sums is not None and frame_to_mel_bin is not None:
                mel_power_chunk = fb @ power.T  # (n_mels, clen)
                mel_db_chunk = 10.0 * np.log10(np.maximum(mel_power_chunk, 1e-12))
                bins = frame_to_mel_bin[c0:c1]
                np.add.at(mel_bin_sums.T, bins, mel_db_chunk.T)
                np.add.at(mel_bin_counts, bins, 1)
                np.add.at(mel_time_sums, bins, timestamps[c0:c1])

        # Dynamic range (P95 - P10 of active frames > -90 dBFS)
        active_db = frame_rms_dbfs[frame_rms_dbfs > -90.0]
        dyn_range = (
            round(float(np.percentile(active_db, 95) - np.percentile(active_db, 10)), 2)
            if active_db.size >= 4
            else 0.0
        )

        # Frequency distribution across standard bands (20 Hz to Nyquist)
        mean_power = power_sum_accum / float(num_frames)
        total_mean_power = float(np.sum(mean_power))
        freq_dist: dict[str, float] = {}
        nyquist = sr / 2.0
        for band_name, f_lo, f_hi in FREQ_BANDS:
            hi = min(f_hi, nyquist)
            if total_mean_power <= 1e-24 or f_lo >= hi:
                freq_dist[band_name] = 0.0
                continue
            mask = (freqs >= f_lo) & (freqs < hi if f_hi < nyquist else freqs <= hi)
            share = float(np.sum(mean_power[mask])) / total_mean_power
            freq_dist[band_name] = round(share, 4)

        # Thresholded ACI excluding near-zero numerical leakage bins
        aci: float | None = None
        if num_frames > 1 and total_mean_power > 1e-24:
            peak_bin_sum = float(np.max(mag_sum_accum))
            noise_floor = max(ACI_ABS_MEAN_MAG_FLOOR * num_frames, ACI_REL_PEAK_RATIO * peak_bin_sum)
            valid_bins = mag_sum_accum > noise_floor
            if np.any(valid_bins):
                aci = round(float(np.sum(aci_diff_accum[valid_bins] / mag_sum_accum[valid_bins])), 4)

        # Normalized Shannon spectral entropy [0, 1] (scale-invariant)
        spectral_entropy: float | None = None
        if total_mean_power > 1e-24 and mean_power.size > 1:
            prob = mean_power / total_mean_power
            nz = prob[prob > 1e-18]
            ent = -float(np.sum(nz * np.log2(nz))) / math.log2(mean_power.size)
            spectral_entropy = round(max(0.0, min(1.0, ent)), 4)

        hop_seconds = hop_length / sr
        silence_regions, silence_ratio = _detect_silence_regions(
            frame_rms_dbfs,
            timestamps,
            hop_seconds,
            duration,
            req.silence_threshold_dbfs,
            req.min_silence_duration_s,
        )

        meta = FeatureMeta(
            n_fft=n_fft,
            hop_length=hop_length,
            window=req.window,
            overlap_ratio=overlap_ratio,
            sample_rate_hz=sr,
            channel_policy=channel_policy,
        )

        def pack(name: str, unit: str, arr: np.ndarray) -> AcousticFeature:
            ds_t, ds_v, is_ds = _downsample_series(timestamps, arr, self._max_frame_bins)
            return AcousticFeature(
                name=name,
                unit=unit,
                summary=_summarize(arr),
                timestamps_s=ds_t,
                values=ds_v,
                meta=meta,
                downsampled=is_ds,
            )

        features = {
            "rms_energy": pack("rms_energy", "linear", frame_rms),
            "energy_progression": pack("energy_progression", "dBFS", frame_rms_dbfs),
            "peak_amplitude": pack("peak_amplitude", "linear", frame_peak),
            "zero_crossing_rate": pack("zero_crossing_rate", "ratio", zcr),
            "spectral_centroid": pack("spectral_centroid", "Hz", centroid),
            "spectral_bandwidth": pack("spectral_bandwidth", "Hz", bandwidth),
            "spectral_rolloff": pack("spectral_rolloff", "Hz", rolloff),
            "spectral_flux": pack("spectral_flux", "l2_norm", flux),
        }

        mel_preview: MelSpectrogramPreview | None = None
        if mel_bin_sums is not None and mel_bin_counts is not None and mel_time_sums is not None and mel_freqs is not None:
            safe_counts = np.maximum(1, mel_bin_counts)
            ds_mel = mel_bin_sums / safe_counts[np.newaxis, :]
            raw_max = float(np.max(ds_mel)) if ds_mel.size > 0 else -100.0
            db_max = max(-100.0, raw_max)
            db_min = max(-120.0, db_max - 80.0)
            ds_mel = np.clip(ds_mel, db_min, db_max)
            ds_mel_t = [round(float(v), 3) for v in (mel_time_sums / safe_counts)]

            mel_preview = MelSpectrogramPreview(
                n_mels=self._spectrogram_n_mels,
                frame_count=int(ds_mel.shape[1]),
                freq_min_hz=20.0,
                freq_max_hz=round(float(sr / 2.0), 1),
                timestamps_s=ds_mel_t,
                mel_frequencies_hz=[round(float(f), 1) for f in mel_freqs],
                db_min=round(db_min, 2),
                db_max=round(db_max, 2),
                values_db=[[round(float(v), 1) for v in row] for row in ds_mel],
            )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        metadata = AnalysisMetadata(
            processing_duration_ms=elapsed_ms,
            runtime="numpy+scipy-cpu",
            engine_name=ENGINE_NAME,
            engine_version=ENGINE_VERSION,
            preprocessing={
                "source_sample_rate_hz": sr,
                "channels": channels,
                "channel_policy": channel_policy,
                "n_fft": n_fft,
                "hop_length": hop_length,
                "window": req.window,
                "chunk_frames": effective_chunk,
                "num_frames_analyzed": num_frames,
                "aci_abs_mean_mag_floor": ACI_ABS_MEAN_MAG_FLOOR,
                "aci_rel_peak_ratio": ACI_REL_PEAK_RATIO,
            },
            execution_mode="local_cpu",
            completed_at=datetime.now(timezone.utc),
        )

        profile = AcousticProfile(
            recording_id=recording_id,
            status="ready",
            sample_rate_hz=sr,
            channels=channels,
            channel_policy=channel_policy,
            duration_seconds=round(duration, 6),
            summary=AcousticSummary(
                peak_amplitude=round(peak_amp, 6),
                peak_dbfs=peak_dbfs,
                rms_dbfs=rms_dbfs_global,
                integrated_lufs=lufs,
                crest_factor_db=crest_db,
                dynamic_range_db=dyn_range,
                dc_offset=dc_offset,
                stereo_correlation=stereo_corr,
                silence_ratio=silence_ratio,
                acoustic_complexity_index=aci,
                spectral_entropy=spectral_entropy,
            ),
            frequency_distribution=freq_dist,
            features=features,
            silence_regions=silence_regions,
            mel_spectrogram=None,
            metadata=metadata,
        )
        return profile, mel_preview
