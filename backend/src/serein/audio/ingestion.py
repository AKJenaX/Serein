import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from serein.audio.ffmpeg import FFmpegClient
from serein.audio.processing import AudioProcessor
from serein.audio.validation import (
    normalize_title,
    sanitize_filename,
    validate_extension_and_mime,
    validate_magic_bytes,
    validate_probed_audio,
)
from serein.core.config import Settings
from serein.core.exceptions import PayloadTooLargeError, ValidationError
from serein.domain.models import CanonicalAudioInfo, ProbedAudioInfo, WaveformData


@dataclass(slots=True)
class IngestedAudio:
    """Validated, probed, and converted artifacts produced inside a temporary workspace."""

    title: str
    original_filename: str
    extension: str
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    original_path: Path
    canonical_path: Path
    metadata: ProbedAudioInfo
    canonical: CanonicalAudioInfo
    waveform: WaveformData


class AudioIngestionPipeline:
    """Orchestrates upload validation, metadata extraction, canonical WAV conversion, and peaks."""

    def __init__(
        self,
        *,
        settings: Settings,
        ffmpeg_client: FFmpegClient,
        audio_processor: AudioProcessor,
    ) -> None:
        self._settings = settings
        self._ffmpeg = ffmpeg_client
        self._processor = audio_processor

    def _stream_to_temp_file(self, source: BinaryIO, destination: Path) -> tuple[int, str]:
        hasher = hashlib.sha256()
        total_bytes = 0
        max_bytes = self._settings.max_upload_bytes
        chunk_size = self._settings.upload_chunk_bytes

        with destination.open("wb") as out:
            while True:
                chunk = source.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise PayloadTooLargeError(
                        f"File exceeds the maximum upload size of {max_bytes // (1024 * 1024)} MiB.",
                        details={"max_upload_bytes": max_bytes},
                    )
                hasher.update(chunk)
                out.write(chunk)

        if total_bytes == 0:
            raise ValidationError("Uploaded file is empty.", code="EMPTY_FILE")

        return total_bytes, hasher.hexdigest()

    def process_stream(
        self,
        *,
        source: BinaryIO,
        filename: str | None,
        content_type: str | None,
        title: str | None,
        workspace_dir: Path,
    ) -> IngestedAudio:
        """Run full validation and conversion into caller-managed temporary directory."""
        safe_filename = sanitize_filename(filename)
        ext, mime_type = validate_extension_and_mime(safe_filename, content_type)
        resolved_title = normalize_title(title, safe_filename)

        original_path = workspace_dir / f"original{ext}"
        canonical_path = workspace_dir / "canonical.wav"

        file_size_bytes, sha256_hash = self._stream_to_temp_file(source, original_path)
        validate_magic_bytes(original_path, ext)

        metadata = self._ffmpeg.probe(original_path)
        validate_probed_audio(
            metadata,
            ext,
            min_duration_seconds=self._settings.min_duration_seconds,
            max_duration_seconds=self._settings.max_duration_seconds,
        )

        canonical = self._processor.convert_to_canonical(
            original_path,
            canonical_path,
            input_channels=metadata.channels,
        )
        waveform = self._processor.extract_waveform_peaks(canonical_path)

        return IngestedAudio(
            title=resolved_title,
            original_filename=safe_filename,
            extension=ext,
            mime_type=mime_type,
            file_size_bytes=file_size_bytes,
            sha256_hash=sha256_hash,
            original_path=original_path,
            canonical_path=canonical_path,
            metadata=metadata,
            canonical=canonical,
            waveform=waveform,
        )

    def create_workspace(self) -> tempfile.TemporaryDirectory[str]:
        return tempfile.TemporaryDirectory(prefix="serein_ingest_")
