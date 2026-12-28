import uuid

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from serein.db.models import ProcessingJob, utc_now
from serein.domain.models import JobStatus, JobType


class JobService:
    """Manages ProcessingJob records and state transitions."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create_job(
        self,
        *,
        recording_id: str,
        job_type: JobType = JobType.INGEST,
        stage: str = "queued",
    ) -> ProcessingJob:
        job = ProcessingJob(
            id=str(uuid.uuid4()),
            recording_id=recording_id,
            job_type=job_type.value,
            status=JobStatus.QUEUED.value,
            stage=stage,
            progress_pct=0,
        )
        self._session.add(job)
        self._session.flush()
        return job

    def mark_running(self, job: ProcessingJob, *, stage: str, progress_pct: int = 10) -> ProcessingJob:
        now = utc_now()
        if job.started_at is None:
            job.started_at = now
        job.status = JobStatus.RUNNING.value
        job.stage = stage
        job.progress_pct = max(0, min(100, progress_pct))
        job.updated_at = now
        self._session.flush()
        return job

    def mark_succeeded(self, job: ProcessingJob, *, stage: str = "completed") -> ProcessingJob:
        now = utc_now()
        if job.started_at is None:
            job.started_at = now
        job.status = JobStatus.SUCCEEDED.value
        job.stage = stage
        job.progress_pct = 100
        job.error_message = None
        job.completed_at = now
        job.updated_at = now
        self._session.flush()
        return job

    def mark_failed(self, job: ProcessingJob, *, stage: str, error_message: str) -> ProcessingJob:
        now = utc_now()
        if job.started_at is None:
            job.started_at = now
        job.status = JobStatus.FAILED.value
        job.stage = stage
        job.error_message = error_message[:2000]
        job.completed_at = now
        job.updated_at = now
        self._session.flush()
        return job

    def get_latest_for_recording(self, recording_id: str) -> ProcessingJob | None:
        stmt = (
            select(ProcessingJob)
            .where(ProcessingJob.recording_id == recording_id)
            .order_by(desc(ProcessingJob.created_at))
            .limit(1)
        )
        return self._session.scalars(stmt).first()
