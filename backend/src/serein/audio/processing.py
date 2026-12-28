import array
import math
import sys
import wave
from pathlib import Path

from serein.audio.ffmpeg import FFmpegClient
from serein.core.exceptions import ProcessingError
from serein.domain.models import CanonicalAudioInfo, WaveformData

CANONICAL_CODEC = "pcm_s16le"
CANONICAL_BIT_DEPTH = 16
INT16_SCALE = 32768.0
CHUNK_FRAMES = 65536


def _to_dbfs(linear: float) -> float | None:
    if linear <= 0.0:
        return None
    return round(max(-120.0, 20.0 * math.log10(linear)), 2)


class AudioProcessor:
    """CPU-compatible audio processor for canonicalization and waveform peak extraction."""

    def __init__(
        self,
        ffmpeg_client: FFmpegClient,
        *,
        canonical_sample_rate_hz: int = 44100,
        canonical_max_channels: int = 2,
        waveform_peaks_bins: int = 800,
    ) -> None:
        self._ffmpeg = ffmpeg_client
        self._canonical_sample_rate_hz = canonical_sample_rate_hz
        self._canonical_max_channels = canonical_max_channels
        self._waveform_peaks_bins = waveform_peaks_bins

    def target_channels(self, input_channels: int) -> int:
        return max(1, min(input_channels, self._canonical_max_channels))

    def convert_to_canonical(
        self,
        input_path: Path,
        output_path: Path,
        *,
        input_channels: int,
    ) -> CanonicalAudioInfo:
        """Convert validated source audio to canonical pcm_s16le WAV."""
        channels = self.target_channels(input_channels)
        self._ffmpeg.convert_to_canonical_wav(
            input_path,
            output_path,
            sample_rate_hz=self._canonical_sample_rate_hz,
            channels=channels,
        )

        try:
            with wave.open(str(output_path), "rb") as wf:
                wav_channels = wf.getnchannels()
                sample_rate = wf.getframerate()
                sample_width = wf.getsampwidth()
                total_frames = wf.getnframes()
        except (wave.Error, OSError) as exc:
            raise ProcessingError(
                f"Generated canonical WAV is unreadable: {exc}",
                code="CANONICAL_WAV_INVALID",
            ) from exc

        if sample_width != 2 or total_frames <= 0:
            raise ProcessingError(
                "Generated canonical WAV did not match expected 16-bit PCM format.",
                code="CANONICAL_WAV_INVALID",
            )

        return CanonicalAudioInfo(
            codec=CANONICAL_CODEC,
            sample_rate_hz=sample_rate,
            channels=wav_channels,
            bit_depth=CANONICAL_BIT_DEPTH,
            duration_seconds=total_frames / sample_rate,
            size_bytes=output_path.stat().st_size,
        )

    def extract_waveform_peaks(self, wav_path: Path) -> WaveformData:
        """Stream a 16-bit PCM WAV file in chunks and produce normalized [min, max] bins."""
        try:
            with wave.open(str(wav_path), "rb") as wf:
                channels = wf.getnchannels()
                sample_rate = wf.getframerate()
                sample_width = wf.getsampwidth()
                total_frames = wf.getnframes()

                if sample_width != 2:
                    raise ProcessingError(
                        f"Expected 16-bit PCM WAV for peak extraction, got {sample_width * 8}-bit."
                    )
                if total_frames <= 0:
                    raise ProcessingError("Cannot extract waveform peaks from empty audio.")

                bin_count = min(self._waveform_peaks_bins, total_frames)
                bin_mins = [1.0] * bin_count
                bin_maxs = [-1.0] * bin_count
                bin_populated = [False] * bin_count

                max_abs = 0.0
                sum_sq = 0.0
                total_samples_read = 0
                frames_processed = 0

                while True:
                    raw = wf.readframes(CHUNK_FRAMES)
                    if not raw:
                        break
                    samples = array.array("h")
                    samples.frombytes(raw)
                    if sys.byteorder != "little":
                        samples.byteswap()

                    n_frames = len(samples) // channels
                    if n_frames == 0:
                        continue

                    if channels == 1:
                        for i in range(n_frames):
                            val = samples[i] / INT16_SCALE
                            abs_val = val if val >= 0.0 else -val
                            if abs_val > max_abs:
                                max_abs = abs_val
                            sum_sq += val * val
                            bin_idx = ((frames_processed + i) * bin_count) // total_frames
                            if bin_idx >= bin_count:
                                bin_idx = bin_count - 1
                            if not bin_populated[bin_idx]:
                                bin_mins[bin_idx] = val
                                bin_maxs[bin_idx] = val
                                bin_populated[bin_idx] = True
                            else:
                                if val < bin_mins[bin_idx]:
                                    bin_mins[bin_idx] = val
                                if val > bin_maxs[bin_idx]:
                                    bin_maxs[bin_idx] = val
                    else:
                        inv_channels = 1.0 / channels
                        for i in range(n_frames):
                            base = i * channels
                            acc = 0.0
                            for ch in range(channels):
                                ch_val = samples[base + ch] / INT16_SCALE
                                acc += ch_val
                                abs_ch = ch_val if ch_val >= 0.0 else -ch_val
                                if abs_ch > max_abs:
                                    max_abs = abs_ch
                                sum_sq += ch_val * ch_val
                            mono = acc * inv_channels
                            bin_idx = ((frames_processed + i) * bin_count) // total_frames
                            if bin_idx >= bin_count:
                                bin_idx = bin_count - 1
                            if not bin_populated[bin_idx]:
                                bin_mins[bin_idx] = mono
                                bin_maxs[bin_idx] = mono
                                bin_populated[bin_idx] = True
                            else:
                                if mono < bin_mins[bin_idx]:
                                    bin_mins[bin_idx] = mono
                                if mono > bin_maxs[bin_idx]:
                                    bin_maxs[bin_idx] = mono

                    frames_processed += n_frames
                    total_samples_read += n_frames * channels
        except (wave.Error, OSError) as exc:
            raise ProcessingError(
                f"Failed to read canonical WAV during waveform analysis: {exc}"
            ) from exc

        peaks = [
            [round(bin_mins[i], 4), round(bin_maxs[i], 4)] if bin_populated[i] else [0.0, 0.0]
            for i in range(bin_count)
        ]
        rms_linear = math.sqrt(sum_sq / total_samples_read) if total_samples_read > 0 else 0.0

        return WaveformData(
            bin_count=bin_count,
            duration_seconds=total_frames / sample_rate,
            sample_rate_hz=sample_rate,
            channels=channels,
            peak_dbfs=_to_dbfs(max_abs),
            rms_dbfs=_to_dbfs(rms_linear),
            peaks=peaks,
        )
