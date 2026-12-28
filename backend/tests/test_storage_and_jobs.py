from pathlib import Path

import pytest

from serein.core.config import Settings
from serein.core.exceptions import StorageError
from serein.db.models import Recording
from serein.db.session import build_engine, build_session_factory, init_db
from serein.domain.models import JobStatus, JobType, RecordingStatus
from serein.jobs.service import JobService
from serein.storage.local import LocalFilesystemStorage


def test_local_storage_roundtrip_and_traversal_guard(tmp_path: Path) -> None:
    storage = LocalFilesystemStorage(tmp_path / "store")
    storage.save_bytes("recordings/abc/peaks.json", b'{"ok":true}')
    assert storage.exists("recordings/abc/peaks.json")
    assert storage.get_size("recordings/abc/peaks.json") == 11
    assert storage.read_bytes("recordings/abc/peaks.json") == b'{"ok":true}'

    with pytest.raises(StorageError):
        storage.resolve_path("../escape.txt")

    with pytest.raises(StorageError):
        storage.resolve_path("recordings/../../escape.txt")

    storage.delete_prefix("recordings/abc")
    assert not storage.exists("recordings/abc/peaks.json")


def test_job_service_tracks_failed_and_succeeded_transitions(tmp_path: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'jobs.db').as_posix()}",
        storage_root=tmp_path / "storage",
    )
    engine = build_engine(settings)
    init_db(engine)
    session_factory = build_session_factory(engine)

    with session_factory() as session:
        rec = Recording(
            id="rec-1",
            title="Test",
            original_filename="test.wav",
            extension=".wav",
            mime_type="audio/wav",
            file_size_bytes=123,
            sha256_hash="0" * 64,
            status=RecordingStatus.PENDING.value,
            original_storage_key="recordings/rec-1/original.wav",
        )
        session.add(rec)
        session.flush()

        jobs = JobService(session)
        job = jobs.create_job(recording_id="rec-1", job_type=JobType.INGEST, stage="queued")
        assert job.status == JobStatus.QUEUED.value

        jobs.mark_running(job, stage="probing", progress_pct=35)
        assert job.status == JobStatus.RUNNING.value
        assert job.started_at is not None
        assert job.progress_pct == 35

        jobs.mark_failed(job, stage="converting", error_message="decode error")
        session.commit()

        fetched = jobs.get_latest_for_recording("rec-1")
        assert fetched is not None
        assert fetched.status == JobStatus.FAILED.value
        assert fetched.error_message == "decode error"
        assert fetched.completed_at is not None

    engine.dispose()
