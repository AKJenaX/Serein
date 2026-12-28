"""Bounded-memory time-window acoustic characterization reusing Phase 2B DSP conventions.

Scientific notice:
- Measures the MIXED canonical waveform strictly within each component's unioned active
  occurrence intervals. Overlapping sources contribute to every metric.
- Undefined metrics on digital silence or ultra-short windows return `None` rather than
  misleading zeros.
- Never sets `measurement_scope="source_isolated"`.
"""

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from serein.audio.components.aggregator import AggregatedCandidate
from serein.audio.engines.analysis_scipy import FREQ_BANDS, _to_dbfs
from serein.domain.audio import AudioBuffer
from serein.domain.components import AcousticCharacteristics

CHARACTERIZER_VERSION = "1.0.0"
_STREAM_READ_FRAMES = 65536


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    cur_s, cur_e = ordered[0]
    out: list[tuple[float, float]] = []
    for s, e in ordered[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            out.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    out.append((cur_s, cur_e))
    return out


class _WindowAccumulator:
    """Streaming multichannel accumulator over STFT frames inside a component's active windows."""

    def __init__(self, sample_rate_hz: int, channels: int, n_fft: int, hop_length: int, window_name: str) -> None:
        self._sr = sample_rate_hz
        self._channels = channels
        self._n_fft = n_fft
        self._hop = hop_length
        self._win = signal.get_window(window_name, n_fft, fftbins=True).astype(np.float64)
        self._win_norm_sq = max(1e-24, float(np.sum(self._win ** 2)))
        self._freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate_hz)
        self._n_bins = self._freqs.size

        self.total_samples = 0
        self.sum_sq = 0.0
        self.frame_count = 0
        self.power_sum = np.zeros(self._n_bins, dtype=np.float64)
        self.zcr_sum = 0.0
        self.centroid_sum = 0.0
        self.centroid_sq_sum = 0.0
        self.bandwidth_sum = 0.0
        self.rolloff_sum = 0.0
        self.flatness_sum = 0.0
        self.active_spec_frames = 0
        self.rms_db_sum = 0.0
        self.rms_db_sq_sum = 0.0
        self.active_rms_frames = 0

    def ingest_segment(self, seg: np.ndarray) -> None:
        """Process a (channels, samples) float32 segment in bounded frame chunks."""
        channels, seg_len = seg.shape
        if seg_len <= 0:
            return
        seg64 = seg.astype(np.float64, copy=False)
        self.total_samples += seg_len
        self.sum_sq += float(np.sum(seg64 * seg64))

        # Use smaller power-of-2 FFT only if the entire segment is shorter than configured n_fft
        if seg_len < self._n_fft:
            eff_n_fft = self._n_fft
            padded = np.pad(seg, ((0, 0), (0, eff_n_fft - seg_len)), mode="constant")
            frames = padded[:, np.newaxis, :]  # (C, 1, n_fft)
            self._process_frame_chunk(frames)
            return

        num_frames = 1 + int(math.ceil((seg_len - self._n_fft) / self._hop))
        chunk_frames = 256
        for c0 in range(0, num_frames, chunk_frames):
            c1 = min(num_frames, c0 + chunk_frames)
            clen = c1 - c0
            s0 = c0 * self._hop
            needed_end = s0 + (clen - 1) * self._hop + self._n_fft
            raw_end = min(seg_len, needed_end)
            part = seg[:, s0:raw_end]
            if raw_end < needed_end:
                part = np.pad(part, ((0, 0), (0, needed_end - raw_end)), mode="constant")
            else:
                part = np.ascontiguousarray(part)
            views = np.lib.stride_tricks.sliding_window_view(part, self._n_fft, axis=1)
            frames = views[:, :: self._hop, :][:, :clen, :]
            self._process_frame_chunk(frames)

    def _process_frame_chunk(self, frames: np.ndarray) -> None:
        # frames: (C, clen, n_fft)
        clen = frames.shape[1]
        self.frame_count += clen

        # Multichannel frame RMS (never cancels anti-phase stereo)
        c_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=(0, 2)))
        pos_mask = c_rms > 1e-12
        if np.any(pos_mask):
            dbs = 20.0 * np.log10(c_rms[pos_mask])
            self.rms_db_sum += float(np.sum(dbs))
            self.rms_db_sq_sum += float(np.sum(dbs * dbs))
            self.active_rms_frames += int(np.sum(pos_mask))

        # Per-channel ZCR averaged across channels
        signs = np.signbit(frames)
        self.zcr_sum += float(np.sum(np.mean(signs[:, :, 1:] != signs[:, :, :-1], axis=(0, 2))))

        # Incoherent channel-averaged power spectrum
        power = np.zeros((clen, self._n_bins), dtype=np.float64)
        for ch_idx in range(self._channels):
            spec = np.fft.rfft(frames[ch_idx].astype(np.float64) * self._win[np.newaxis, :], axis=1)
            power += (spec.real ** 2 + spec.imag ** 2) / self._win_norm_sq
        power /= float(self._channels)
        self.power_sum += np.sum(power, axis=0)

        mag = np.sqrt(power)
        mag_sum = np.sum(mag, axis=1)
        total_energy = np.sum(power, axis=1)
        active = (mag_sum > 1e-12) & (total_energy > 1e-24)
        if not np.any(active):
            return

        a_mag = mag[active]
        a_pow = power[active]
        a_mag_sum = mag_sum[active]
        a_tot = total_energy[active]

        cent = np.sum(a_mag * self._freqs[np.newaxis, :], axis=1) / a_mag_sum
        diff_sq = (self._freqs[np.newaxis, :] - cent[:, np.newaxis]) ** 2
        bw = np.sqrt(np.maximum(0.0, np.sum(a_mag * diff_sq, axis=1) / a_mag_sum))

        cum = np.cumsum(a_pow, axis=1)
        roll_idx = np.argmax(cum >= (0.85 * a_tot)[:, np.newaxis], axis=1)
        roll = self._freqs[roll_idx]

        # Spectral flatness = geometric_mean(power) / arithmetic_mean(power)
        arith_mean = np.mean(a_pow, axis=1)
        geom_mean = np.exp(np.mean(np.log(np.maximum(a_pow, 1e-24)), axis=1))
        flat = np.clip(geom_mean / np.maximum(arith_mean, 1e-24), 0.0, 1.0)

        self.centroid_sum += float(np.sum(cent))
        self.centroid_sq_sum += float(np.sum(cent * cent))
        self.bandwidth_sum += float(np.sum(bw))
        self.rolloff_sum += float(np.sum(roll))
        self.flatness_sum += float(np.sum(flat))
        self.active_spec_frames += int(a_pow.shape[0])

    def finalize(self, recording_rms_dbfs: float | None) -> AcousticCharacteristics:
        channel_policy = (
            "stereo_incoherent_power_average" if self._channels == 2 else "mono_native"
        )
        if self.total_samples == 0 or self.frame_count == 0:
            return AcousticCharacteristics(
                measurement_scope="time_window_mixture",
                recording_rms_dbfs=recording_rms_dbfs,
                channel_policy=channel_policy,
                analyzed_frame_count=0,
            )

        rms_lin = math.sqrt(self.sum_sq / (self._channels * self.total_samples))
        rms_dbfs = _to_dbfs(rms_lin)
        rel_db = (
            round(rms_dbfs - recording_rms_dbfs, 2)
            if rms_dbfs is not None and recording_rms_dbfs is not None
            else None
        )

        # Frequency distribution (20 Hz to Nyquist)
        mean_power = self.power_sum / float(self.frame_count)
        total_mean_power = float(np.sum(mean_power))
        freq_dist: dict[str, float] = {}
        nyquist = self._sr / 2.0
        for band_name, f_lo, f_hi in FREQ_BANDS:
            hi = min(f_hi, nyquist)
            if total_mean_power <= 1e-24 or f_lo >= hi:
                freq_dist[band_name] = 0.0
                continue
            mask = (self._freqs >= f_lo) & (self._freqs < hi if f_hi < nyquist else self._freqs <= hi)
            freq_dist[band_name] = round(float(np.sum(mean_power[mask])) / total_mean_power, 4)

        zcr_val = round(min(1.0, max(0.0, self.zcr_sum / self.frame_count)), 4)

        centroid = bw = flatness = rolloff = cent_var = None
        if self.active_spec_frames > 0 and total_mean_power > 1e-24:
            n = float(self.active_spec_frames)
            c_mean = self.centroid_sum / n
            centroid = round(max(0.0, c_mean), 2)
            bw = round(max(0.0, self.bandwidth_sum / n), 2)
            flatness = round(min(1.0, max(0.0, self.flatness_sum / n)), 4)
            rolloff = round(max(0.0, self.rolloff_sum / n), 2)
            if self.active_spec_frames >= 2:
                var = max(0.0, (self.centroid_sq_sum / n) - (c_mean * c_mean))
                cent_var = round(math.sqrt(var), 2)

        rms_var: float | None = None
        if self.active_rms_frames >= 2:
            n_r = float(self.active_rms_frames)
            r_mean = self.rms_db_sum / n_r
            var_r = max(0.0, (self.rms_db_sq_sum / n_r) - (r_mean * r_mean))
            rms_var = round(math.sqrt(var_r), 2)

        # Undefined spectral metrics stay None on digital silence.
        return AcousticCharacteristics(
            measurement_scope="time_window_mixture",
            recording_rms_dbfs=recording_rms_dbfs,
            window_rms_linear=round(rms_lin, 6),
            window_rms_dbfs=rms_dbfs,
            relative_energy_db=rel_db,
            spectral_centroid_hz=centroid,
            spectral_bandwidth_hz=bw,
            spectral_flatness=flatness,
            spectral_rolloff_hz=rolloff,
            zero_crossing_rate=zcr_val if rms_lin > 0.0 else 0.0,
            temporal_rms_variability_db=rms_var,
            temporal_centroid_variability_hz=cent_var,
            frequency_distribution=freq_dist,
            channel_policy=channel_policy,
            analyzed_frame_count=self.frame_count,
        )


def characterize_intervals_from_buffer(
    buffer: AudioBuffer,
    intervals_s: list[tuple[float, float]],
    *,
    recording_rms_dbfs: float | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    window: str = "hann",
) -> AcousticCharacteristics:
    """Characterize unioned time intervals from an in-memory AudioBuffer (for unit tests/reuse)."""
    if buffer.frame_count <= 0:
        raise ValueError("Cannot characterize an empty AudioBuffer.")
    if not np.isfinite(buffer.samples).all():
        raise ValueError("Cannot characterize audio containing NaN or Inf.")

    if recording_rms_dbfs is None:
        s64 = buffer.samples.astype(np.float64)
        global_rms = math.sqrt(float(np.mean(s64 * s64)))
        recording_rms_dbfs = _to_dbfs(global_rms)

    eff_n_fft = min(n_fft, max(256, 2 ** int(math.floor(math.log2(max(256, buffer.frame_count))))))
    eff_hop = min(hop_length, eff_n_fft)
    acc = _WindowAccumulator(buffer.sample_rate_hz, buffer.channels, eff_n_fft, eff_hop, window)
    for s_sec, e_sec in _merge_intervals(intervals_s):
        i0 = max(0, min(buffer.frame_count, int(round(s_sec * buffer.sample_rate_hz))))
        i1 = max(i0, min(buffer.frame_count, int(round(e_sec * buffer.sample_rate_hz))))
        if i1 > i0:
            acc.ingest_segment(buffer.samples[:, i0:i1])
    return acc.finalize(recording_rms_dbfs)


def _compute_recording_rms_streaming(snd: sf.SoundFile) -> float | None:
    snd.seek(0)
    sum_sq = 0.0
    total = 0
    while True:
        chunk = snd.read(_STREAM_READ_FRAMES, dtype="float32", always_2d=True)
        if chunk.shape[0] == 0:
            break
        c64 = chunk.astype(np.float64)
        sum_sq += float(np.sum(c64 * c64))
        total += chunk.shape[0] * chunk.shape[1]
    if total == 0:
        return None
    return _to_dbfs(math.sqrt(sum_sq / total))


def characterize_components_from_file(
    canonical_path: Path,
    candidates: list[AggregatedCandidate],
    *,
    recording_rms_dbfs: float | None = None,
    n_fft: int = 2048,
    hop_length: int = 512,
    window: str = "hann",
) -> dict[str, AcousticCharacteristics]:
    """Stream canonical WAV directly via seeked bounded reads; never loads the full file."""
    if not candidates:
        return {}

    results: dict[str, AcousticCharacteristics] = {}
    with sf.SoundFile(str(canonical_path), mode="r") as snd:
        sr = snd.samplerate
        channels = snd.channels
        total_frames = len(snd)
        if channels not in (1, 2):
            raise ValueError(f"Unsupported channel count {channels}; expected 1 or 2.")

        rec_rms = recording_rms_dbfs if recording_rms_dbfs is not None else _compute_recording_rms_streaming(snd)
        eff_n_fft = min(n_fft, max(256, 2 ** int(math.floor(math.log2(max(256, total_frames))))))
        eff_hop = min(hop_length, eff_n_fft)

        for cand in candidates:
            acc = _WindowAccumulator(sr, channels, eff_n_fft, eff_hop, window)
            for s_sec, e_sec in _merge_intervals([(o.start_s, o.end_s) for o in cand.occurrences]):
                i0 = max(0, min(total_frames, int(round(s_sec * sr))))
                i1 = max(i0, min(total_frames, int(round(e_sec * sr))))
                if i1 <= i0:
                    continue
                snd.seek(i0)
                remaining = i1 - i0
                while remaining > 0:
                    take = min(_STREAM_READ_FRAMES, remaining)
                    data = snd.read(take, dtype="float32", always_2d=True)  # (frames, channels)
                    if data.shape[0] == 0:
                        break
                    seg = np.ascontiguousarray(data.T, dtype=np.float32)
                    if not np.isfinite(seg).all():
                        raise ValueError("Canonical audio contains non-finite samples.")
                    acc.ingest_segment(seg)
                    remaining -= data.shape[0]
            results[cand.component_id] = acc.finalize(rec_rms)

    return results
