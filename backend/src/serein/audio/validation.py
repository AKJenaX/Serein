import math
import re
import struct
from pathlib import Path

from serein.core.exceptions import (
    CorruptedAudioError,
    UnsupportedMediaError,
    ValidationError,
)
from serein.domain.models import ProbedAudioInfo

SUPPORTED_EXTENSIONS: dict[str, set[str]] = {
    ".wav": {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"},
    ".mp3": {"audio/mpeg", "audio/mp3", "audio/x-mp3"},
    ".flac": {"audio/flac", "audio/x-flac"},
    ".m4a": {"audio/mp4", "audio/x-m4a", "audio/m4a", "audio/aac", "audio/x-aac"},
}

GENERIC_BINARY_MIMES = {"application/octet-stream", "binary/octet-stream", ""}

CANONICAL_PLAYBACK_MIMES: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
}

EXPECTED_FFPROBE_FORMATS: dict[str, set[str]] = {
    ".wav": {"wav", "rf64"},
    ".mp3": {"mp3"},
    ".flac": {"flac"},
    ".m4a": {"mov", "mp4", "m4a"},
}

_SAFE_TITLE_RE = re.compile(r"[\x00-\x1f\x7f]+")


def sanitize_filename(raw_filename: str | None) -> str:
    """Strip directory traversal components and control characters from an upload name."""
    if not raw_filename:
        raise ValidationError("Upload filename is required.", code="MISSING_FILENAME")

    # Handle both POSIX and Windows separators regardless of host OS
    name = raw_filename.replace("\\", "/").split("/")[-1]
    name = _SAFE_TITLE_RE.sub("", name).strip()
    if not name or name in {".", ".."}:
        raise ValidationError("Upload filename is invalid.", code="INVALID_FILENAME")

    return name[:255]


def normalize_title(raw_title: str | None, fallback_filename: str) -> str:
    if raw_title:
        cleaned = _SAFE_TITLE_RE.sub("", raw_title).strip()
        if cleaned:
            return cleaned[:255]
    return Path(fallback_filename).stem[:255] or fallback_filename[:255]


def validate_extension_and_mime(filename: str, content_type: str | None) -> tuple[str, str]:
    """Validate file extension and MIME type; returns (lowercase_ext, normalized_mime)."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedMediaError(
            f"Unsupported file extension '{ext or '(none)'}'. Supported formats: {supported}.",
            details={"extension": ext, "supported_extensions": sorted(SUPPORTED_EXTENSIONS)},
        )

    raw_mime = (content_type or "").split(";")[0].strip().lower()
    allowed_mimes = SUPPORTED_EXTENSIONS[ext]

    if raw_mime not in allowed_mimes and raw_mime not in GENERIC_BINARY_MIMES:
        raise UnsupportedMediaError(
            f"MIME type '{raw_mime}' is not valid for '{ext}' audio files.",
            details={
                "extension": ext,
                "content_type": raw_mime,
                "allowed_mime_types": sorted(allowed_mimes),
            },
        )

    normalized_mime = raw_mime if raw_mime in allowed_mimes else CANONICAL_PLAYBACK_MIMES[ext]
    return ext, normalized_mime


def _is_valid_mp3_sync(header: bytes) -> bool:
    if len(header) < 2:
        return False
    b0, b1 = header[0], header[1]
    if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
        return False
    version_bits = (b1 >> 3) & 0x03  # 01 is reserved
    layer_bits = (b1 >> 1) & 0x03    # 00 is reserved
    return version_bits != 0x01 and layer_bits != 0x00


def validate_magic_bytes(file_path: Path, ext: str) -> None:
    """Inspect leading bytes to verify the file matches its declared audio container."""
    with file_path.open("rb") as fh:
        header = fh.read(16)

    if len(header) < 4:
        raise CorruptedAudioError(
            "Uploaded file is too small to be a valid audio file.",
            details={"bytes_read": len(header)},
        )

    valid = False
    if ext == ".wav":
        valid = len(header) >= 12 and header[:4] in {b"RIFF", b"RF64"} and header[8:12] == b"WAVE"
        if valid and header[:4] == b"RIFF":
            riff_size = struct.unpack("<I", header[4:8])[0]
            actual_size = file_path.stat().st_size
            # Ignore 0xFFFFFFFF streaming sentinel; otherwise detect truncated RIFF payload.
            if riff_size != 0xFFFFFFFF and actual_size < riff_size + 8:
                raise CorruptedAudioError(
                    "WAV file appears truncated (file size is smaller than RIFF header length).",
                    code="TRUNCATED_WAV",
                    details={"declared_bytes": riff_size + 8, "actual_bytes": actual_size},
                )
    elif ext == ".flac":
        valid = header[:4] == b"fLaC"
    elif ext == ".mp3":
        valid = header[:3] == b"ID3" or _is_valid_mp3_sync(header[:2])
    elif ext == ".m4a":
        valid = len(header) >= 8 and header[4:8] == b"ftyp"

    if not valid:
        raise CorruptedAudioError(
            f"File content signature does not match the '{ext}' audio format.",
            code="INVALID_AUDIO_SIGNATURE",
            details={"extension": ext},
        )


def validate_probed_audio(
    info: ProbedAudioInfo,
    ext: str,
    *,
    min_duration_seconds: float,
    max_duration_seconds: float,
) -> None:
    """Validate FFprobe container, stream, duration, sample-rate, and channel integrity."""
    format_tokens = {token.strip().lower() for token in info.format_name.split(",") if token.strip()}
    expected_tokens = EXPECTED_FFPROBE_FORMATS[ext]
    if not (format_tokens & expected_tokens):
        raise CorruptedAudioError(
            f"Detected container format '{info.format_name}' does not match '{ext}'.",
            code="FORMAT_MISMATCH",
            details={"extension": ext, "detected_format": info.format_name},
        )

    # Reject disguised video files (allow embedded album art marked attached_pic)
    streams = info.raw_probe.get("streams", [])
    for stream in streams:
        if stream.get("codec_type") == "video":
            disposition = stream.get("disposition") or {}
            if disposition.get("attached_pic") != 1:
                raise UnsupportedMediaError(
                    "Video files are not supported. Please upload an audio-only recording.",
                    code="VIDEO_STREAM_REJECTED",
                    details={"codec_name": stream.get("codec_name")},
                )

    if info.sample_rate_hz <= 0:
        raise CorruptedAudioError(
            "Audio file reports an invalid sample rate.",
            details={"sample_rate_hz": info.sample_rate_hz},
        )

    if info.channels <= 0:
        raise CorruptedAudioError(
            "Audio file reports an invalid channel count.",
            details={"channels": info.channels},
        )

    if not math.isfinite(info.duration_seconds) or info.duration_seconds <= 0:
        raise CorruptedAudioError(
            "Audio file reports an invalid or zero duration.",
            details={"duration_seconds": info.duration_seconds},
        )

    if info.duration_seconds < min_duration_seconds:
        raise ValidationError(
            f"Audio duration ({info.duration_seconds:.3f}s) is shorter than the minimum "
            f"allowed ({min_duration_seconds:.2f}s).",
            code="DURATION_TOO_SHORT",
            details={
                "duration_seconds": info.duration_seconds,
                "min_duration_seconds": min_duration_seconds,
            },
        )

    if info.duration_seconds > max_duration_seconds:
        raise ValidationError(
            f"Audio duration ({info.duration_seconds:.2f}s) exceeds the maximum "
            f"allowed ({max_duration_seconds:.2f}s).",
            code="DURATION_TOO_LONG",
            details={
                "duration_seconds": info.duration_seconds,
                "max_duration_seconds": max_duration_seconds,
            },
        )
