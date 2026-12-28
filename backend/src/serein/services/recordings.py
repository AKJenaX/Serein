import json
import logging
import uuid
from pathlib import Path
from typing import Any, BinaryIO

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, joinedload

from serein.audio.ingestion import AudioIngestionPipeline
from serein.core.exceptions import NotFoundError
from serein.db.models import AudioMetadata, ProcessingJob, Recording
from serein.domain.models import AudioVariant, JobType, RecordingStatus
from serein.jobs.service import JobService
from serein.storage.base import StorageBackend

logger = logging.getLogger(__name__)


class RecordingService:
    """Coordinates audio ingestion, storage persistence, and database records."""

    def __init__(
        self,
        *,
        session: Session,
        storage: StorageBackend,
        ingestion: AudioIngestionPipeline,
        jobs: JobService,
    ) -> None:
        self._session = session
        self._storage = storage
        self._ingestion = ingestion
        self._jobs = jobs

    def ingest_upload(
        self,
        *,
        source: BinaryIO,
        filename: str | None,
        content_type: str | None,
        title: str | None = None,
    ) -> tuple[Recording, ProcessingJob, dict[str, Any]]:
        """Validate, convert, store, and persist an uploaded recording."""
        with self._ingestion.create_workspace() as temp_dir:
            ingested = self._ingestion.process_stream(
                source=source,
                filename=filename,
                content_type=content_type,
                title=title,
                workspace_dir=Path(temp_dir),
            )

            recording_id = str(uuid.uuid4())
            prefix = f"recordings/{recording_id}"
            original_key = f"{prefix}/original{ingested.extension}"
            canonical_key = f"{prefix}/canonical.wav"
            peaks_key = f"{prefix}/peaks.json"
            waveform_dict = ingested.waveform.to_dict()

            try:
                # Never overwrite originals: each recording lives under an immutable UUID prefix.
                self._storage.save_file(original_key, ingested.original_path)
                self._storage.save_file(canonical_key, ingested.canonical_path)
                self._storage.save_bytes(
                    peaks_key,
                    json.dumps(waveform_dict, separators=(",", ":")).encode("utf-8"),
                )

                recording = Recording(
                    id=recording_id,
                    title=ingested.title,
                    original_filename=ingested.original_filename,
                    extension=ingested.extension,
                    mime_type=ingested.mime_type,
                    file_size_bytes=ingested.file_size_bytes,
                    sha256_hash=ingested.sha256_hash,
                    status=RecordingStatus.PROCESSING.value,
                    original_storage_key=original_key,
                    canonical_storage_key=canonical_key,
                    peaks_storage_key=peaks_key,
                )
                self._session.add(recording)
                self._session.flush()

                metadata = AudioMetadata(
                    recording_id=recording_id,
                    format_name=ingested.metadata.format_name,
                    codec_name=ingested.metadata.codec_name,
                    duration_seconds=ingested.metadata.duration_seconds,
                    sample_rate_hz=ingested.metadata.sample_rate_hz,
                    channels=ingested.metadata.channels,
                    channel_layout=ingested.metadata.channel_layout,
                    bit_depth=ingested.metadata.bit_depth,
                    bit_rate_bps=ingested.metadata.bit_rate_bps,
                    sample_count=ingested.metadata.sample_count,
                    canonical_codec=ingested.canonical.codec,
                    canonical_sample_rate_hz=ingested.canonical.sample_rate_hz,
                    canonical_channels=ingested.canonical.channels,
                    canonical_bit_depth=ingested.canonical.bit_depth,
                    canonical_size_bytes=ingested.canonical.size_bytes,
                    peak_dbfs=ingested.waveform.peak_dbfs,
                    rms_dbfs=ingested.waveform.rms_dbfs,
                    raw_probe_json=json.dumps(ingested.metadata.raw_probe),
                )
                self._session.add(metadata)

                job = self._jobs.create_job(
                    recording_id=recording_id,
                    job_type=JobType.INGEST,
                    stage="ingesting",
                )
                self._jobs.mark_running(job, stage="persisting_artifacts", progress_pct=90)
                recording.status = RecordingStatus.READY.value
                self._jobs.mark_succeeded(job, stage="completed")

                self._session.commit()
                self._session.refresh(recording)
                self._session.refresh(job)
                logger.info(
                    "Ingested recording %s (%s, %.2fs, %d Hz, %d ch)",
                    recording.id,
                    recording.original_filename,
                    metadata.duration_seconds,
                    metadata.sample_rate_hz,
                    metadata.channels,
                )
                return recording, job, waveform_dict
            except Exception:
                self._session.rollback()
                try:
                    self._storage.delete_prefix(prefix)
                except Exception:
                    logger.exception("Failed to clean up storage prefix %s after error", prefix)
                raise

    def list_recordings(
        self, *, limit: int = 50, offset: int = 0
    ) -> tuple[list[tuple[Recording, ProcessingJob | None]], int]:
        total = self._session.scalar(select(func.count()).select_from(Recording)) or 0
        stmt = (
            select(Recording)
            .options(joinedload(Recording.audio_metadata))
            .order_by(desc(Recording.created_at))
            .limit(limit)
            .offset(offset)
        )
        recordings = list(self._session.scalars(stmt).all())
        items = [(rec, self._jobs.get_latest_for_recording(rec.id)) for rec in recordings]
        return items, total

    def get_recording(self, recording_id: str) -> tuple[Recording, ProcessingJob | None, dict[str, Any] | None]:
        stmt = (
            select(Recording)
            .options(joinedload(Recording.audio_metadata))
            .where(Recording.id == recording_id)
        )
        recording = self._session.scalars(stmt).first()
        if recording is None:
            raise NotFoundError(
                f"Recording '{recording_id}' was not found.",
                code="RECORDING_NOT_FOUND",
                details={"recording_id": recording_id},
            )

        latest_job = self._jobs.get_latest_for_recording(recording.id)
        waveform: dict[str, Any] | None = None
        if recording.peaks_storage_key and self._storage.exists(recording.peaks_storage_key):
            waveform = json.loads(self._storage.read_bytes(recording.peaks_storage_key).decode("utf-8"))

        return recording, latest_job, waveform

    def get_audio_file(self, recording_id: str, variant: AudioVariant) -> tuple[Path, str, str]:
        recording = self._session.get(Recording, recording_id)
        if recording is None:
            raise NotFoundError(
                f"Recording '{recording_id}' was not found.",
                code="RECORDING_NOT_FOUND",
                details={"recording_id": recording_id},
            )

        if variant == AudioVariant.ORIGINAL:
            key = recording.original_storage_key
            media_type = recording.mime_type
            download_name = recording.original_filename
        else:
            key = recording.canonical_storage_key or ""
            media_type = "audio/wav"
            download_name = f"{Path(recording.original_filename).stem}_canonical.wav"

        if not key or not self._storage.exists(key):
            raise NotFoundError(
                f"Audio file variant '{variant.value}' is not available for recording '{recording_id}'.",
                code="AUDIO_FILE_NOT_FOUND",
                details={"recording_id": recording_id, "variant": variant.value},
            )

        return self._storage.resolve_path(key), media_type, download_name

    def delete_recording(self, recording_id: str) -> None:
        recording = self._session.get(Recording, recording_id)
        if recording is None:
            raise NotFoundError(
                f"Recording '{recording_id}' was not found.",
                code="RECORDING_NOT_FOUND",
                details={"recording_id": recording_id},
            )

        prefix = f"recordings/{recording_id}"
        self._session.delete(recording)
        self._session.commit()

        try:
            self._storage.delete_prefix(prefix)
        except Exception:
            logger.exception("Deleted DB row %s but failed to remove storage prefix %s", recording_id, prefix)
