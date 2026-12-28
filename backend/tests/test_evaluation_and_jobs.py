from pathlib import Path

import numpy as np

from serein.audio.evaluate import evaluate_audio_buffers
from serein.core.config import Settings
from serein.db.models import ProcessingJob, Recording
from serein.db.session import build_engine, build_session_factory, init_db
from serein.domain.audio import AudioBuffer, TimeSpan
from serein.domain.models import JobStatus, JobType, RecordingStatus
from serein.domain.plan import ActionType, TargetSelector, TransformationPlan, TransformOperation
from serein.jobs.runner import BackgroundJobRunner
from serein.jobs.service import JobService


def _sine_buffer(sr: int = 44100, duration_s: float = 1.0, channels: int = 1, amp: float = 0.3) -> AudioBuffer:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    wave = amp * np.sin(2.0 * np.pi * 440.0 * t)
    if channels == 2:
        samples = np.vstack([wave, wave]).astype(np.float32)
        return AudioBuffer(samples, sr, "stereo")
    return AudioBuffer(wave[np.newaxis, :].astype(np.float32), sr, "mono")


def test_evaluator_detects_nan_inf_clipping_duration_and_channel_mismatch() -> None:
    src = _sine_buffer(duration_s=1.0, channels=1, amp=0.3)

    bad_samples = src.samples.copy()
    bad_samples[0, 10] = np.nan
    bad_samples[0, 11] = np.inf
    nan_buf = AudioBuffer(bad_samples, 44100, "mono")
    nan_report = evaluate_audio_buffers(src, nan_buf)
    assert nan_report.overall_status == "fail"
    assert nan_report.metrics.nan_count == 1
    assert nan_report.metrics.inf_count == 1
    assert nan_report.semantic_evaluation.status == "not_evaluated"

    # Clipping detection
    clip_buf = _sine_buffer(duration_s=1.0, channels=1, amp=1.25)
    clip_report = evaluate_audio_buffers(src, clip_buf)
    clip_check = next(c for c in clip_report.checks if c.name == "clipping_detection")
    assert clip_check.status == "fail"
    assert clip_report.metrics.clipped_samples > 0

    # Duration + channel mismatch
    short_stereo = _sine_buffer(duration_s=0.5, channels=2, amp=0.3)
    mismatch_report = evaluate_audio_buffers(src, short_stereo)
    by_name = {c.name: c.status for c in mismatch_report.checks}
    assert by_name["channel_consistency"] == "fail"
    assert by_name["duration_preservation"] == "fail"


def test_evaluator_checks_reconstruction_and_residual_preservation() -> None:
    src = _sine_buffer(duration_s=2.0, channels=2, amp=0.3)
    stem = AudioBuffer(src.samples * 0.4, 44100, "stereo")
    residual = AudioBuffer(src.samples * 0.6, 44100, "stereo")

    plan = TransformationPlan(
        plan_id="p-eval",
        recording_id="rec",
        operations=[
            TransformOperation(
                op_id="op1",
                order=1,
                target=TargetSelector(
                    label="horn",
                    time_ranges=[TimeSpan(start_s=0.5, end_s=1.0)],
                ),
                action=ActionType.SUPPRESS,
            )
        ],
    )
    out = src.copy()
    out.samples[:, int(0.5 * 44100) : int(1.0 * 44100)] *= 0.2

    report = evaluate_audio_buffers(
        src,
        out,
        plan=plan,
        stems={"horn": stem},
        residual=residual,
    )
    by_name = {c.name: c.status for c in report.checks}
    assert by_name["reconstruction_integrity"] == "pass"
    assert by_name["residual_preservation"] == "pass"
    assert report.metrics.residual_correlation is not None
    assert report.metrics.residual_correlation > 0.999


def test_evaluator_fails_on_mismatched_stem_and_residual_dimensions() -> None:
    """F-04: Never silently skip mismatched stem or residual arrays."""
    src = _sine_buffer(duration_s=1.0, channels=2, amp=0.3)
    good_res = AudioBuffer(src.samples.copy(), 44100, "stereo")

    for case_name, bad_stems, bad_residual in [
        ("short_stem", {"horn": AudioBuffer(src.samples[:, :1000], 44100, "stereo")}, good_res),
        ("long_stem", {"horn": _sine_buffer(duration_s=1.5, channels=2, amp=0.1)}, good_res),
        ("wrong_channels", {"horn": _sine_buffer(duration_s=1.0, channels=1, amp=0.1)}, good_res),
        (
            "wrong_residual",
            {"horn": AudioBuffer(np.zeros_like(src.samples), 44100, "stereo")},
            AudioBuffer(src.samples[:, :500], 44100, "stereo"),
        ),
    ]:
        report = evaluate_audio_buffers(src, src, stems=bad_stems, residual=bad_residual)
        chk = next(c for c in report.checks if c.name == "reconstruction_integrity")
        assert chk.status == "fail", f"{case_name} should fail reconstruction_integrity"
        assert report.overall_status == "fail"
        assert chk.measured["mismatches"], f"{case_name} missing mismatch details"


def test_evaluator_detects_opposite_polarity_dc_and_uses_resolved_ops() -> None:
    """F-10 & F-11: Per-channel DC offset + exclude skipped conflict ops from deltas."""
    sr = 44100
    dc_stereo = np.vstack([
        np.full(sr, 0.05, dtype=np.float32),
        np.full(sr, -0.05, dtype=np.float32),
    ])
    dc_buf = AudioBuffer(dc_stereo, sr, "stereo")
    dc_report = evaluate_audio_buffers(dc_buf, dc_buf)
    assert dc_report.metrics.output_dc_offset == 0.05
    loud_chk = next(c for c in dc_report.checks if c.name == "loudness_and_peak")
    assert loud_chk.status == "warn"

    # Skipped conflicting op must NOT appear in operation_deltas
    src = _sine_buffer(duration_s=2.0, channels=2, amp=0.3)
    plan = TransformationPlan(
        plan_id="p-res",
        recording_id="rec",
        conflict_policy="priority_desc",
        operations=[
            TransformOperation(
                op_id="winner_keep",
                order=1,
                priority=90,
                target=TargetSelector(label="horn"),
                action=ActionType.PRESERVE,
            ),
            TransformOperation(
                op_id="skipped_cut",
                order=2,
                priority=10,
                target=TargetSelector(
                    label="horn",
                    time_ranges=[TimeSpan(start_s=0.2, end_s=0.5), TimeSpan(start_s=1.2, end_s=1.5)],
                ),
                action=ActionType.SUPPRESS,
            ),
        ],
    )
    res_report = evaluate_audio_buffers(src, src, plan=plan)
    assert [d.op_id for d in res_report.operation_deltas] == ["winner_keep"]


def test_evaluator_handles_silence_and_short_audio() -> None:
    silent = AudioBuffer(np.zeros((1, 44100), dtype=np.float32), 44100, "mono")
    rep_silent = evaluate_audio_buffers(silent, silent)
    assert rep_silent.metrics.input_lufs is None
    assert rep_silent.metrics.output_lufs is None
    assert rep_silent.overall_status == "pass"

    short = _sine_buffer(duration_s=0.1, channels=1, amp=0.2)
    rep_short = evaluate_audio_buffers(short, short)
    assert rep_short.metrics.output_lufs is None
    assert rep_short.overall_status == "pass"


def test_background_job_runner_handles_success_failure_and_recovery(tmp_path: Path) -> None:
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'runner.db').as_posix()}",
        storage_root=tmp_path / "storage",
    )
    engine = build_engine(settings)
    init_db(engine)
    session_factory = build_session_factory(engine)

    with session_factory() as session:
        session.add(
            Recording(
                id="rec-job-1",
                title="Job Test",
                original_filename="job.wav",
                extension=".wav",
                mime_type="audio/wav",
                file_size_bytes=42,
                sha256_hash="b" * 64,
                status=RecordingStatus.READY.value,
                original_storage_key="recordings/rec-job-1/original.wav",
            )
        )
        # Simulate stale running job left over from a crash
        jobs = JobService(session)
        stale = jobs.create_job(recording_id="rec-job-1", job_type=JobType.TRANSFORM)
        jobs.mark_running(stale, stage="filtering", progress_pct=40)
        stale_id = stale.id
        session.commit()

    runner = BackgroundJobRunner(session_factory, max_workers=2)
    recovered = runner.mark_interrupted_jobs_failed()
    assert recovered == 1

    stages: list[str] = []

    def ok_task(report) -> None:
        report("loading", 25)
        stages.append("loading")
        report("rendering", 75)
        stages.append("rendering")

    def fail_task(report) -> None:
        report("filtering", 50)
        raise RuntimeError("simulated DSP failure")

    ok_id, ok_future = runner.submit(
        recording_id="rec-job-1",
        job_type=JobType.TRANSFORM,
        task=ok_task,
    )
    fail_id, fail_future = runner.submit(
        recording_id="rec-job-1",
        job_type=JobType.EVALUATE,
        task=fail_task,
    )
    ok_future.result(timeout=10)
    fail_future.result(timeout=10)
    runner.shutdown(wait=True)

    with session_factory() as session:
        stale_row = session.get(ProcessingJob, stale_id)
        ok_row = session.get(ProcessingJob, ok_id)
        fail_row = session.get(ProcessingJob, fail_id)

        assert stale_row is not None and stale_row.status == JobStatus.FAILED.value
        assert "interrupted" in (stale_row.error_message or "").lower()

        assert ok_row is not None and ok_row.status == JobStatus.SUCCEEDED.value
        assert ok_row.progress_pct == 100
        assert ok_row.completed_at is not None

        assert fail_row is not None and fail_row.status == JobStatus.FAILED.value
        assert fail_row.stage == "filtering"
        assert "simulated DSP failure" in (fail_row.error_message or "")

    assert stages == ["loading", "rendering"]

    # F-09: Submission after shutdown must raise without leaving orphaned queued rows
    import pytest

    with pytest.raises(RuntimeError):
        runner.submit(recording_id="rec-job-1", job_type=JobType.TRANSFORM, task=ok_task)

    with session_factory() as session:
        queued_count = session.query(ProcessingJob).filter_by(status=JobStatus.QUEUED.value).count()
    assert queued_count == 0

    # F-09: Executor submit failure marks the created row failed rather than stuck queued
    runner2 = BackgroundJobRunner(session_factory, max_workers=1)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("executor full")

    runner2._executor.submit = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="executor full"):
        runner2.submit(recording_id="rec-job-1", job_type=JobType.TRANSFORM, task=ok_task)

    with session_factory() as session:
        queued_after = session.query(ProcessingJob).filter_by(status=JobStatus.QUEUED.value).count()
        failed_rows = session.query(ProcessingJob).filter_by(status=JobStatus.FAILED.value).all()
    assert queued_after == 0
    assert any("executor full" in (r.error_message or "") for r in failed_rows)
    runner2.shutdown(wait=True)

    engine.dispose()
