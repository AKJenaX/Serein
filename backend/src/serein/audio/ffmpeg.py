import json
import logging
import math
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from serein.core.exceptions import CorruptedAudioError, ProcessingError, ValidationError
from serein.domain.models import ProbedAudioInfo

logger = logging.getLogger(__name__)

_ALLOWED_WAV_CODECS = {"pcm_s16le", "pcm_f32le"}
_SAFE_FILTER_RE = re.compile(r"^[a-z]+=[a-zA-Z0-9._:=+-]+$")
_FORBIDDEN_FILTER_TOKENS = ("amovie", "movie", "afir", "sendcmd", "sofalizer", "ladspa", "subtitles")


def _require_finite_range(name: str, value: float, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"Filter parameter '{name}' must be numeric.")
    fval = float(value)
    if not math.isfinite(fval) or fval < lo or fval > hi:
        raise ValidationError(f"Filter parameter '{name}' ({fval}) must be within [{lo}, {hi}].")
    return fval


@dataclass(frozen=True, slots=True)
class VolumeFilter:
    gain_db: float

    def compile(self) -> str:
        db = _require_finite_range("gain_db", self.gain_db, -60.0, 18.0)
        return f"volume={db:.4f}dB"


@dataclass(frozen=True, slots=True)
class HighPassFilter:
    freq_hz: float
    poles: Literal[1, 2] = 2

    def compile(self) -> str:
        freq = _require_finite_range("freq_hz", self.freq_hz, 10.0, 20000.0)
        if self.poles not in (1, 2):
            raise ValidationError("HighPassFilter poles must be 1 or 2.")
        return f"highpass=f={freq:.2f}:poles={self.poles}"


@dataclass(frozen=True, slots=True)
class LowPassFilter:
    freq_hz: float
    poles: Literal[1, 2] = 2

    def compile(self) -> str:
        freq = _require_finite_range("freq_hz", self.freq_hz, 20.0, 24000.0)
        if self.poles not in (1, 2):
            raise ValidationError("LowPassFilter poles must be 1 or 2.")
        return f"lowpass=f={freq:.2f}:poles={self.poles}"


@dataclass(frozen=True, slots=True)
class EqualizerFilter:
    freq_hz: float
    gain_db: float
    width_q: float = 1.0

    def compile(self) -> str:
        freq = _require_finite_range("freq_hz", self.freq_hz, 20.0, 20000.0)
        gain = _require_finite_range("gain_db", self.gain_db, -36.0, 18.0)
        q = _require_finite_range("width_q", self.width_q, 0.1, 20.0)
        return f"equalizer=f={freq:.2f}:t=q:w={q:.3f}:g={gain:.3f}"


@dataclass(frozen=True, slots=True)
class LimiterFilter:
    limit_db: float = -1.0
    attack_ms: float = 5.0
    release_ms: float = 50.0

    def compile(self) -> str:
        limit_db = _require_finite_range("limit_db", self.limit_db, -24.0, -0.1)
        attack = _require_finite_range("attack_ms", self.attack_ms, 0.1, 80.0)
        release = _require_finite_range("release_ms", self.release_ms, 1.0, 8000.0)
        limit_lin = 10.0 ** (limit_db / 20.0)
        return f"alimiter=limit={limit_lin:.6f}:attack={attack:.2f}:release={release:.2f}:level=false"


@dataclass(frozen=True, slots=True)
class LoudnormFilter:
    target_i: float = -16.0
    true_peak: float = -1.5
    lra: float = 11.0

    def compile(self) -> str:
        target_i = _require_finite_range("target_i", self.target_i, -40.0, -5.0)
        tp = _require_finite_range("true_peak", self.true_peak, -9.0, -0.1)
        lra = _require_finite_range("lra", self.lra, 1.0, 20.0)
        return f"loudnorm=I={target_i:.2f}:TP={tp:.2f}:LRA={lra:.2f}"


AudioFilterSpec = (
    VolumeFilter
    | HighPassFilter
    | LowPassFilter
    | EqualizerFilter
    | LimiterFilter
    | LoudnormFilter
)
_ALLOWED_FILTER_TYPES = (
    VolumeFilter,
    HighPassFilter,
    LowPassFilter,
    EqualizerFilter,
    LimiterFilter,
    LoudnormFilter,
)


def _parse_int(value: Any) -> int | None:
    if value is None or value == "" or value == "N/A":
        return None
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _parse_float(value: Any) -> float | None:
    if value is None or value == "" or value == "N/A":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed


class FFmpegClient:
    """Safe subprocess wrapper around FFmpeg and FFprobe binaries."""

    def __init__(
        self,
        *,
        ffmpeg_path: str | None = None,
        ffprobe_path: str | None = None,
        timeout_seconds: int = 120,
    ) -> None:
        self._configured_ffmpeg = ffmpeg_path
        self._configured_ffprobe = ffprobe_path
        self._timeout_seconds = timeout_seconds

    def resolve_ffmpeg(self) -> str | None:
        return self._configured_ffmpeg or shutil.which("ffmpeg")

    def resolve_ffprobe(self) -> str | None:
        return self._configured_ffprobe or shutil.which("ffprobe")

    def check_availability(self) -> dict[str, Any]:
        """Report availability and first-line versions for FFmpeg and FFprobe."""
        result: dict[str, Any] = {
            "ffmpeg_available": False,
            "ffprobe_available": False,
            "ffmpeg_version": None,
            "ffprobe_version": None,
        }

        for tool, resolver in (
            ("ffmpeg", self.resolve_ffmpeg),
            ("ffprobe", self.resolve_ffprobe),
        ):
            binary = resolver()
            if not binary:
                continue
            try:
                proc = subprocess.run(
                    [binary, "-version"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5,
                    shell=False,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                continue

            if proc.returncode == 0:
                first_line = (proc.stdout or "").splitlines()[0].strip() if proc.stdout else None
                result[f"{tool}_available"] = True
                result[f"{tool}_version"] = first_line

        return result

    def _require_binary(self, name: str, resolved: str | None) -> str:
        if not resolved:
            raise ProcessingError(
                f"{name} binary was not found. Install FFmpeg and ensure it is on PATH "
                f"or set SEREIN_{name.upper()}_PATH.",
                code="FFMPEG_NOT_AVAILABLE",
                status_code=503,
            )
        return resolved

    def probe(self, input_path: Path) -> ProbedAudioInfo:
        """Extract audio stream and container metadata via FFprobe."""
        ffprobe = self._require_binary("ffprobe", self.resolve_ffprobe())
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(input_path),
        ]

        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout_seconds,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ProcessingError(
                "Timed out while inspecting audio metadata.",
                code="FFPROBE_TIMEOUT",
            ) from exc
        except OSError as exc:
            raise ProcessingError(
                f"Failed to execute ffprobe: {exc}",
                code="FFPROBE_EXECUTION_FAILED",
            ) from exc

        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            logger.warning("ffprobe failed for %s: %s", input_path.name, stderr)
            raise CorruptedAudioError(
                "Audio file could not be parsed by FFprobe. The file may be corrupted or unsupported.",
                details={"reason": stderr[:300] if stderr else "ffprobe returned non-zero exit code"},
            )

        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise CorruptedAudioError("FFprobe returned malformed metadata output.") from exc

        streams = payload.get("streams") or []
        audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if audio_stream is None:
            raise CorruptedAudioError(
                "No readable audio stream was found in the uploaded file.",
                code="NO_AUDIO_STREAM",
            )

        fmt = payload.get("format") or {}
        format_name = str(fmt.get("format_name") or "").strip()
        codec_name = str(audio_stream.get("codec_name") or "").strip() or "unknown"

        sample_rate_hz = _parse_int(audio_stream.get("sample_rate")) or 0
        channels = _parse_int(audio_stream.get("channels")) or 0
        channel_layout = audio_stream.get("channel_layout")
        if channel_layout in (None, "", "unknown"):
            channel_layout = None

        duration_seconds = (
            _parse_float(audio_stream.get("duration"))
            or _parse_float(fmt.get("duration"))
            or 0.0
        )

        bit_depth = (
            _parse_int(audio_stream.get("bits_per_sample"))
            or _parse_int(audio_stream.get("bits_per_raw_sample"))
        )
        if bit_depth == 0:
            bit_depth = None

        bit_rate_bps = (
            _parse_int(audio_stream.get("bit_rate"))
            or _parse_int(fmt.get("bit_rate"))
        )

        sample_count = _parse_int(audio_stream.get("duration_ts"))
        time_base = str(audio_stream.get("time_base") or "")
        if sample_count is not None and time_base != f"1/{sample_rate_hz}":
            sample_count = None
        if sample_count is None and duration_seconds > 0 and sample_rate_hz > 0:
            sample_count = round(duration_seconds * sample_rate_hz)

        return ProbedAudioInfo(
            format_name=format_name,
            codec_name=codec_name,
            duration_seconds=duration_seconds,
            sample_rate_hz=sample_rate_hz,
            channels=channels,
            channel_layout=str(channel_layout) if channel_layout else None,
            bit_depth=bit_depth,
            bit_rate_bps=bit_rate_bps,
            sample_count=sample_count,
            raw_probe=payload,
        )

    def convert_to_canonical_wav(
        self,
        input_path: Path,
        output_path: Path,
        *,
        sample_rate_hz: int,
        channels: int,
    ) -> None:
        """Decode the primary audio stream strictly (-xerror) into 16-bit PCM WAV."""
        ffmpeg = self._require_binary("ffmpeg", self.resolve_ffmpeg())
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(input_path),
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate_hz),
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            str(output_path),
        ]

        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout_seconds,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ProcessingError(
                "Timed out while converting audio to canonical WAV.",
                code="FFMPEG_TIMEOUT",
            ) from exc
        except OSError as exc:
            raise ProcessingError(
                f"Failed to execute ffmpeg: {exc}",
                code="FFMPEG_EXECUTION_FAILED",
            ) from exc

        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            logger.warning("ffmpeg conversion failed for %s: %s", input_path.name, stderr)
            raise CorruptedAudioError(
                "Audio stream failed strict decoding and appears corrupted or truncated.",
                code="CORRUPTED_AUDIO_STREAM",
                details={"reason": stderr[:300] if stderr else "ffmpeg decoding failed"},
            )

        if not output_path.is_file() or output_path.stat().st_size <= 44:
            raise CorruptedAudioError(
                "Converted canonical WAV output was empty.",
                code="EMPTY_DECODED_AUDIO",
            )

    def run_filtergraph(
        self,
        input_path: Path,
        output_path: Path,
        *,
        filters: Sequence[AudioFilterSpec],
        sample_rate_hz: int | None = None,
        channels: int | None = None,
        codec: str = "pcm_s16le",
    ) -> None:
        """Execute an allowlisted typed FFmpeg audio filtergraph with shell=False.

        Raw filter strings are explicitly rejected to prevent FFmpeg filtergraph
        injection (e.g., amovie=, movie=, sendcmd=, afir=, or ';' chains).
        """
        if not filters:
            raise ValidationError("At least one typed audio filter specification is required.")
        if codec not in _ALLOWED_WAV_CODECS:
            raise ValidationError(
                f"Unsupported output WAV codec '{codec}'. Allowed: {sorted(_ALLOWED_WAV_CODECS)}."
            )
        if input_path.resolve() == output_path.resolve():
            raise ValidationError("FFmpeg output path must not overwrite the input file.")
        if input_path.exists() and output_path.exists() and os.path.samefile(input_path, output_path):
            raise ValidationError(
                "FFmpeg output path resolves to the same underlying file as input (hardlink/alias)."
            )

        compiled_filters: list[str] = []
        for spec in filters:
            if not isinstance(spec, _ALLOWED_FILTER_TYPES):
                raise ValidationError(
                    "Raw or unapproved filter expressions are not permitted. "
                    "Use typed AudioFilterSpec instances.",
                    code="INVALID_FILTER_SPEC",
                )
            expr = spec.compile()
            lower_expr = expr.lower()
            if not _SAFE_FILTER_RE.fullmatch(expr) or any(
                tok in lower_expr for tok in _FORBIDDEN_FILTER_TOKENS
            ):
                raise ValidationError(
                    f"Compiled filter expression failed safety validation: {expr!r}",
                    code="INVALID_FILTER_SPEC",
                )
            compiled_filters.append(expr)

        ffmpeg = self._require_binary("ffmpeg", self.resolve_ffmpeg())
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(input_path),
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-af",
            ",".join(compiled_filters),
        ]
        if channels is not None:
            if channels not in (1, 2):
                raise ValidationError(f"Unsupported channel count {channels}; expected 1 or 2.")
            cmd.extend(["-ac", str(channels)])
        if sample_rate_hz is not None:
            if sample_rate_hz <= 0:
                raise ValidationError("sample_rate_hz must be positive.")
            cmd.extend(["-ar", str(sample_rate_hz)])
        cmd.extend(["-c:a", codec, "-f", "wav", str(output_path)])

        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout_seconds,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ProcessingError(
                "Timed out while executing FFmpeg audio filtergraph.",
                code="FFMPEG_TIMEOUT",
            ) from exc
        except OSError as exc:
            raise ProcessingError(
                f"Failed to execute ffmpeg: {exc}",
                code="FFMPEG_EXECUTION_FAILED",
            ) from exc

        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            logger.warning("ffmpeg filtergraph failed for %s: %s", input_path.name, stderr)
            raise ProcessingError(
                "FFmpeg failed while applying audio filters.",
                code="FFMPEG_FILTER_FAILED",
                details={"reason": stderr[:300] if stderr else "ffmpeg returned non-zero exit code"},
            )

        if not output_path.is_file() or output_path.stat().st_size <= 44:
            raise ProcessingError(
                "FFmpeg filtergraph produced an empty WAV file.",
                code="EMPTY_FILTER_OUTPUT",
            )
