import json
import logging
import threading
import uuid

from sqlalchemy import desc, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.orm.exc import StaleDataError

from serein.audio.engines.analysis_scipy import ScipyAcousticAnalysisEngine
from serein.audio.engines.events_yamnet import YamnetSoundEventEngine
from serein.audio.io import load_audio_buffer
from serein.core.exceptions import (
    AnalysisError,
    ConflictError,
    ModelUnavailableError,
    NotFoundError,
    SereinError,
)
from serein.db.models import (
    AudioAnalysisRecord,
    ProcessingJob,
    Recording,
    SoundEventDetectionRecord,
    SoundEventRecord,
    utc_now,
)
from serein.domain.analysis import (
    AcousticAnalysisRequest,
    AcousticProfile,
    AnalysisMetadata,
    ClassActivitySummary,
    EventDetectionConfig,
    EventDetectionResult,
    MelSpectrogramPreview,
    SoundEvent,
)
from serein.domain.models import JobStatus, JobType
from serein.jobs.runner import BackgroundJobRunner, JobCancelledError, ProgressCallback
from serein.services.component_service import ComponentService
from serein.storage.base import StorageBackend

logger = logging.getLogger(__name__)
_SUBMIT_LOCK = threading.Lock()


class AnalysisService:
    """Coordinates acoustic profiling, YAMNet event detection, persistence, and job tracking."""

    def __init__(
        self,
        *,
        session: Session,
        session_factory: sessionmaker[Session],
        storage: StorageBackend,
        job_runner: BackgroundJobRunner,
        acoustic_engine: ScipyAcousticAnalysisEngine,
        event_engine: YamnetSoundEventEngine,
        component_service: ComponentService | None = None,
    ) -> None:
        self._session = session
        self._session_factory = session_factory
        self._storage = storage
        self._job_runner = job_runner
        self._acoustic_engine = acoustic_engine
        self._event_engine = event_engine
        self._component_service = component_service

    def _require_recording(self, recording_id: str) -> Recording:
        recording = self._session.get(Recording, recording_id)
        if recording is None:
            raise NotFoundError(
                f"Recording '{recording_id}' was not found.",
                code="RECORDING_NOT_FOUND",
                details={"recording_id": recording_id},
            )
        if not recording.canonical_storage_key or not self._storage.exists(recording.canonical_storage_key):
            raise NotFoundError(
                f"Canonical audio file is not available for recording '{recording_id}'.",
                code="AUDIO_FILE_NOT_FOUND",
                details={"recording_id": recording_id},
            )
        return recording

    def _check_no_active_job(self, recording_id: str, job_type: JobType) -> None:
        stmt = (
            select(ProcessingJob)
            .where(
                ProcessingJob.recording_id == recording_id,
                ProcessingJob.job_type == job_type.value,
                ProcessingJob.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]),
            )
            .limit(1)
        )
        existing = self._session.scalars(stmt).first()
        if existing is not None:
            raise ConflictError(
                f"An active '{job_type.value}' job is already queued or running for this recording.",
                code="JOB_ALREADY_RUNNING",
                details={"recording_id": recording_id, "job_id": existing.id, "job_type": job_type.value},
            )

    def _safe_delete_storage_key(self, key: str) -> None:
        try:
            self._storage.delete(key)
        except Exception as exc:
            logger.warning("Failed to delete stale storage artifact %s: %s", key, exc)

    def start_acoustic_analysis(
        self, recording_id: str, request: AcousticAnalysisRequest | None = None
    ) -> ProcessingJob:
        recording = self._require_recording(recording_id)
        canonical_key = recording.canonical_storage_key
        assert canonical_key is not None
        req = request or AcousticAnalysisRequest()

        job_id_holder: list[str] = []
        job_id_ready = threading.Event()

        def task(report: ProgressCallback) -> None:
            written_keys: list[str] = []
            try:
                report("loading_audio", 15)
                if not self._storage.exists(canonical_key):
                    raise JobCancelledError("Canonical audio removed before loading.")
                path = self._storage.resolve_path(canonical_key)
                buffer = load_audio_buffer(path, read_only=True)

                report("extracting_acoustic_features", 45)
                profile, mel_preview = self._acoustic_engine.analyze_buffer(buffer, recording_id, req)

                report("persisting_acoustic_profile", 85)
                job_id_ready.wait(timeout=5.0)
                resolved_job_id = job_id_holder[0] if job_id_holder else None
                old_spec_key: str | None = None
                spec_key: str | None = None

                with self._session_factory() as db:
                    if db.get(Recording, recording_id) is None:
                        raise JobCancelledError(
                            f"Recording {recording_id} deleted before acoustic persistence."
                        )

                    prefix = f"recordings/{recording_id}/analysis"
                    profile_key = f"{prefix}/profile.json"
                    if mel_preview is not None:
                        spec_key = f"{prefix}/mel_spectrogram.json"
                        self._storage.save_bytes(
                            spec_key,
                            json.dumps(mel_preview.model_dump(mode="json"), separators=(",", ":")).encode("utf-8"),
                        )
                        written_keys.append(spec_key)
                    self._storage.save_bytes(
                        profile_key,
                        json.dumps(profile.model_dump(mode="json"), separators=(",", ":")).encode("utf-8"),
                    )
                    written_keys.append(profile_key)

                    existing = db.scalars(
                        select(AudioAnalysisRecord).where(AudioAnalysisRecord.recording_id == recording_id)
                    ).first()
                    summary_json = json.dumps(profile.summary.model_dump(mode="json"))
                    if existing is None:
                        db.add(
                            AudioAnalysisRecord(
                                id=str(uuid.uuid4()),
                                recording_id=recording_id,
                                job_id=resolved_job_id,
                                engine_name=profile.metadata.engine_name,
                                engine_version=profile.metadata.engine_version,
                                status="ready",
                                profile_storage_key=profile_key,
                                spectrogram_storage_key=spec_key,
                                summary_json=summary_json,
                                error_message=None,
                            )
                        )
                    else:
                        old_spec_key = existing.spectrogram_storage_key
                        existing.job_id = resolved_job_id
                        existing.engine_name = profile.metadata.engine_name
                        existing.engine_version = profile.metadata.engine_version
                        existing.status = "ready"
                        existing.profile_storage_key = profile_key
                        existing.spectrogram_storage_key = spec_key
                        existing.summary_json = summary_json
                        existing.error_message = None
                        existing.updated_at = utc_now()

                    try:
                        db.commit()
                    except (IntegrityError, StaleDataError) as exc:
                        db.rollback()
                        if db.get(Recording, recording_id) is None:
                            for key in written_keys:
                                self._safe_delete_storage_key(key)
                            raise JobCancelledError(
                                f"Recording {recording_id} deleted concurrently during commit."
                            ) from exc
                        raise

                # Clean up stale spectrogram artifact only AFTER the DB commit succeeds
                # and no other record still references it.
                if old_spec_key and old_spec_key != spec_key:
                    with self._session_factory() as check_db:
                        ref_count = check_db.scalar(
                            select(func.count())
                            .select_from(AudioAnalysisRecord)
                            .where(AudioAnalysisRecord.spectrogram_storage_key == old_spec_key)
                        ) or 0
                    if ref_count == 0:
                        self._safe_delete_storage_key(old_spec_key)
            except (JobCancelledError, SereinError):
                raise
            except Exception as exc:
                logger.exception("Unexpected failure during acoustic analysis for %s", recording_id)
                raise AnalysisError("Internal acoustic analysis error.") from exc

        with _SUBMIT_LOCK:
            self._session.expire_all()
            self._check_no_active_job(recording_id, JobType.ANALYZE)
            job_id, _future = self._job_runner.submit(
                recording_id=recording_id,
                job_type=JobType.ANALYZE,
                task=task,
                initial_stage="queued",
            )
        job_id_holder.append(job_id)
        job_id_ready.set()
        job = self._session.get(ProcessingJob, job_id)
        assert job is not None
        return job

    def start_event_detection(
        self, recording_id: str, config: EventDetectionConfig | None = None
    ) -> ProcessingJob:
        recording = self._require_recording(recording_id)
        status_info = self._event_engine.get_status()
        if not status_info.get("available"):
            raise ModelUnavailableError(
                f"YAMNet model is unavailable: {status_info.get('reason', 'not configured')}",
                code="MODEL_UNAVAILABLE",
                details=status_info,
            )

        canonical_key = recording.canonical_storage_key
        assert canonical_key is not None
        cfg = config or EventDetectionConfig()

        job_id_holder: list[str] = []
        job_id_ready = threading.Event()

        def task(report: ProgressCallback) -> None:
            written_keys: list[str] = []
            try:
                report("loading_audio", 15)
                if not self._storage.exists(canonical_key):
                    raise JobCancelledError("Canonical audio removed before loading.")
                path = self._storage.resolve_path(canonical_key)
                buffer = load_audio_buffer(path, read_only=True)

                report("running_yamnet_inference", 45)
                result = self._event_engine.detect_buffer(buffer, recording_id, cfg)

                report("persisting_sound_events", 85)
                job_id_ready.wait(timeout=5.0)
                resolved_job_id = job_id_holder[0] if job_id_holder else None
                result_key = f"recordings/{recording_id}/analysis/events.json"
                persisted_det_id: str | None = None
                with self._session_factory() as db:
                    if db.get(Recording, recording_id) is None:
                        raise JobCancelledError(
                            f"Recording {recording_id} deleted before event persistence."
                        )

                    self._storage.save_bytes(
                        result_key,
                        json.dumps(result.model_dump(mode="json"), separators=(",", ":")).encode("utf-8"),
                    )
                    written_keys.append(result_key)

                    existing = db.scalars(
                        select(SoundEventDetectionRecord).where(
                            SoundEventDetectionRecord.recording_id == recording_id
                        )
                    ).first()
                    if existing is not None:
                        db.delete(existing)
                        db.flush()

                    det_id = str(uuid.uuid4())
                    persisted_det_id = det_id
                    detection = SoundEventDetectionRecord(
                        id=det_id,
                        recording_id=recording_id,
                        job_id=resolved_job_id,
                        model_id=result.model_id,
                        model_version=result.model_version,
                        prediction_granularity=result.prediction_granularity,
                        taxonomy=result.taxonomy,
                        frame_count=result.frame_count,
                        config_json=json.dumps(result.config.model_dump(mode="json")),
                        top_classes_json=json.dumps([tc.model_dump(mode="json") for tc in result.top_classes]),
                        warnings_json=json.dumps(result.warnings),
                        metadata_json=json.dumps(result.metadata.model_dump(mode="json")),
                        result_storage_key=result_key,
                        status="ready",
                        error_message=None,
                    )
                    db.add(detection)
                    db.flush()

                    for ev in result.events:
                        db.add(
                            SoundEventRecord(
                                detection_id=det_id,
                                recording_id=recording_id,
                                event_id=ev.event_id,
                                class_name=ev.class_name,
                                class_index=ev.class_index,
                                confidence=ev.confidence,
                                peak_score=ev.peak_score,
                                mean_score=ev.mean_score,
                                start_s=ev.start_s,
                                end_s=ev.end_s,
                                duration_seconds=ev.duration_seconds,
                                frame_count=ev.frame_count,
                                first_frame_index=ev.first_frame_index,
                                last_frame_index=ev.last_frame_index,
                            )
                        )
                    try:
                        db.commit()
                    except (IntegrityError, StaleDataError) as exc:
                        db.rollback()
                        if db.get(Recording, recording_id) is None:
                            for key in written_keys:
                                self._safe_delete_storage_key(key)
                            raise JobCancelledError(
                                f"Recording {recording_id} deleted concurrently during commit."
                            ) from exc
                        raise

                # Phase 2C fault-isolated component enrichment runs strictly AFTER
                # base Phase 2B detection has committed successfully.
                if self._component_service is not None and persisted_det_id is not None:
                    report("enriching_components", 92)
                    self._component_service.enrich_detection(
                        recording_id=recording_id,
                        detection_id=persisted_det_id,
                        job_id=resolved_job_id,
                        canonical_key=canonical_key,
                        recording_duration_s=buffer.duration_seconds,
                        detection_model_id=result.model_id,
                        detection_model_version=result.model_version,
                        events=result.events,
                    )
            except (JobCancelledError, SereinError):
                raise
            except Exception as exc:
                logger.exception("Unexpected failure during event detection for %s", recording_id)
                raise AnalysisError("Internal sound-event detection error.") from exc

        with _SUBMIT_LOCK:
            self._session.expire_all()
            self._check_no_active_job(recording_id, JobType.DETECT_EVENTS)
            job_id, _future = self._job_runner.submit(
                recording_id=recording_id,
                job_type=JobType.DETECT_EVENTS,
                task=task,
                initial_stage="queued",
            )
        job_id_holder.append(job_id)
        job_id_ready.set()
        job = self._session.get(ProcessingJob, job_id)
        assert job is not None
        return job

    def start_combined_analysis(
        self,
        recording_id: str,
        *,
        acoustic_request: AcousticAnalysisRequest | None = None,
        event_config: EventDetectionConfig | None = None,
    ) -> tuple[ProcessingJob, ProcessingJob | None, list[str]]:
        """Launch acoustic profiling and (if available) YAMNet event detection independently."""
        acoustic_job = self.start_acoustic_analysis(recording_id, acoustic_request)
        warnings: list[str] = []
        events_job: ProcessingJob | None = None
        try:
            events_job = self.start_event_detection(recording_id, event_config)
        except ModelUnavailableError as exc:
            warnings.append(f"Skipped sound-event detection: {exc.message}")
        except ConflictError as exc:
            warnings.append(f"Skipped sound-event detection: {exc.message}")
        return acoustic_job, events_job, warnings

    def get_job(self, job_id: str) -> ProcessingJob:
        job = self._session.get(ProcessingJob, job_id)
        if job is None:
            raise NotFoundError(
                f"Analysis job '{job_id}' was not found.",
                code="JOB_NOT_FOUND",
                details={"job_id": job_id},
            )
        return job

    def get_acoustic_profile(self, recording_id: str) -> AcousticProfile:
        self._require_recording(recording_id)
        record = self._session.scalars(
            select(AudioAnalysisRecord).where(AudioAnalysisRecord.recording_id == recording_id)
        ).first()
        if record is None or not self._storage.exists(record.profile_storage_key):
            raise NotFoundError(
                f"No acoustic profile found for recording '{recording_id}'.",
                code="ANALYSIS_NOT_FOUND",
                details={"recording_id": recording_id},
            )
        raw = json.loads(self._storage.read_bytes(record.profile_storage_key).decode("utf-8"))
        profile = AcousticProfile.model_validate(raw)
        if record.spectrogram_storage_key and self._storage.exists(record.spectrogram_storage_key):
            mel_raw = json.loads(self._storage.read_bytes(record.spectrogram_storage_key).decode("utf-8"))
            profile.mel_spectrogram = MelSpectrogramPreview.model_validate(mel_raw)
        return profile

    def get_event_detection(
        self,
        recording_id: str,
        *,
        limit: int = 200,
        offset: int = 0,
        class_name: str | None = None,
    ) -> EventDetectionResult:
        self._require_recording(recording_id)
        det = self._session.scalars(
            select(SoundEventDetectionRecord).where(
                SoundEventDetectionRecord.recording_id == recording_id
            )
        ).first()
        if det is None:
            raise NotFoundError(
                f"No sound-event detection found for recording '{recording_id}'.",
                code="EVENTS_NOT_FOUND",
                details={"recording_id": recording_id},
            )

        filters = [SoundEventRecord.detection_id == det.id]
        if class_name is not None and class_name.strip():
            filters.append(SoundEventRecord.class_name == class_name.strip())

        total_events = int(
            self._session.scalar(
                select(func.count()).select_from(SoundEventRecord).where(*filters)
            )
            or 0
        )

        event_rows = list(
            self._session.scalars(
                select(SoundEventRecord)
                .where(*filters)
                .order_by(
                    SoundEventRecord.start_s.asc(),
                    desc(SoundEventRecord.confidence),
                    SoundEventRecord.event_id.asc(),
                )
                .limit(limit)
                .offset(offset)
            ).all()
        )

        events = [
            SoundEvent(
                event_id=row.event_id,
                class_name=row.class_name,
                class_index=row.class_index,
                confidence=row.confidence,
                peak_score=row.peak_score,
                mean_score=row.mean_score,
                start_s=row.start_s,
                end_s=row.end_s,
                duration_seconds=row.duration_seconds,
                frame_count=row.frame_count,
                first_frame_index=row.first_frame_index,
                last_frame_index=row.last_frame_index,
            )
            for row in event_rows
        ]
        has_more = (offset + len(events)) < total_events

        return EventDetectionResult(
            recording_id=det.recording_id,
            job_id=det.job_id,
            model_id=det.model_id,
            model_version=det.model_version,
            prediction_granularity=det.prediction_granularity,  # type: ignore[arg-type]
            taxonomy=det.taxonomy,
            config=EventDetectionConfig.model_validate_json(det.config_json),
            events=events,
            total_events=total_events,
            limit=limit,
            offset=offset,
            has_more=has_more,
            events_truncated=has_more or offset > 0,
            top_classes=[ClassActivitySummary.model_validate(item) for item in json.loads(det.top_classes_json)],
            frame_count=det.frame_count,
            metadata=AnalysisMetadata.model_validate_json(det.metadata_json),
            warnings=json.loads(det.warnings_json),
            status=det.status,  # type: ignore[arg-type]
        )
