import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from serein.core.exceptions import CorruptedAudioError, ProcessingError
from serein.domain.models import ProbedAudioInfo

logger = logging.getLogger(__name__)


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
