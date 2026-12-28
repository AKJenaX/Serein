import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.orm.exc import StaleDataError

from serein.db.models import ProcessingJob
from serein.domain.models import JobStatus, JobType
from serein.jobs.service import JobService

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, int], None]
JobTask = Callable[[ProgressCallback], Any]


class JobCancelledError(Exception):
    """Raised cleanly when a running job or its parent recording has been deleted."""


class BackgroundJobRunner:
    """Lightweight ThreadPoolExecutor job runner backed by ProcessingJob rows in SQLite."""

    def __init__(self, session_factory: sessionmaker[Session], *, max_workers: int = 2) -> None:
        self._session_factory = session_factory
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers), thread_name_prefix="serein-job"
        )
        self._lock = threading.Lock()
        self._closed = False

    def mark_interrupted_jobs_failed(self) -> int:
        """Mark leftover queued/running jobs from an abrupt shutdown as failed."""
        with self._session_factory() as session:
            stmt = select(ProcessingJob).where(
                ProcessingJob.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value])
            )
            stale = list(session.scalars(stmt).all())
            if not stale:
                return 0
            jobs = JobService(session)
            for job in stale:
                jobs.mark_failed(
                    job,
                    stage=job.stage,
                    error_message="Job interrupted by server restart.",
                )
            session.commit()
            return len(stale)

    def submit(
        self,
        *,
        recording_id: str,
        job_type: JobType,
        task: JobTask,
        initial_stage: str = "queued",
    ) -> tuple[str, Future[None]]:
        """Persist a queued ProcessingJob and schedule work without leaving orphaned rows."""
        with self._lock:
            if self._closed:
                raise RuntimeError("BackgroundJobRunner is shut down and cannot accept new jobs.")

            with self._session_factory() as session:
                jobs = JobService(session)
                job = jobs.create_job(
                    recording_id=recording_id,
                    job_type=job_type,
                    stage=initial_stage,
                )
                session.commit()
                job_id = job.id

            try:
                future: Future[None] = self._executor.submit(self._run_job, job_id, task)
            except Exception as exc:
                with self._session_factory() as session:
                    failed_job = session.get(ProcessingJob, job_id)
                    if failed_job is not None:
                        JobService(session).mark_failed(
                            failed_job,
                            stage=initial_stage,
                            error_message=f"Failed to submit job to executor: {exc}",
                        )
                        session.commit()
                raise

        return job_id, future

    def _run_job(self, job_id: str, task: JobTask) -> None:
        with self._session_factory() as session:
            job = session.get(ProcessingJob, job_id)
            if job is None:
                logger.error("Background job %s disappeared before execution started.", job_id)
                return

            jobs = JobService(session)
            current_stage = "starting"
            jobs.mark_running(job, stage=current_stage, progress_pct=5)
            session.commit()

            def report_progress(stage: str, progress_pct: int) -> None:
                nonlocal current_stage
                current_stage = stage
                if session.get(ProcessingJob, job_id) is None:
                    session.rollback()
                    raise JobCancelledError(f"Job {job_id} no longer exists.")
                try:
                    jobs.mark_running(job, stage=stage, progress_pct=progress_pct)
                    session.commit()
                except StaleDataError as exc:
                    session.rollback()
                    raise JobCancelledError(f"Job {job_id} was deleted while running.") from exc

            try:
                task(report_progress)
            except JobCancelledError:
                session.rollback()
                logger.info(
                    "Background job %s cancelled cleanly during stage '%s' (parent deleted).",
                    job_id,
                    current_stage,
                )
                return
            except Exception as exc:
                session.rollback()
                logger.exception(
                    "Background job %s failed during stage '%s': %s", job_id, current_stage, exc
                )
                failed_job = session.get(ProcessingJob, job_id)
                if failed_job is not None:
                    try:
                        jobs.mark_failed(job=failed_job, stage=current_stage, error_message=str(exc))
                        session.commit()
                    except StaleDataError:
                        session.rollback()
                        logger.info("Background job %s disappeared while recording failure.", job_id)
                return

            completed_job = session.get(ProcessingJob, job_id)
            if completed_job is not None:
                try:
                    jobs.mark_succeeded(completed_job, stage="completed")
                    session.commit()
                except StaleDataError:
                    session.rollback()
                    logger.info("Background job %s disappeared before completion commit.", job_id)

    def shutdown(self, *, wait: bool = True) -> None:
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=wait)
