import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from serein.audio.engines.events_yamnet import (
    YAMNET_NUM_CLASSES,
    YAMNET_WINDOW_SAMPLES,
    YamnetSoundEventEngine,
)
from serein.core.config import BACKEND_ROOT, Settings
from serein.main import create_app


class _StubRuntime:
    runtime_name = "stub-test-runtime"
    input_length = YAMNET_WINDOW_SAMPLES
    num_classes = YAMNET_NUM_CLASSES

    def predict_frame(self, waveform_1d_f32: np.ndarray) -> np.ndarray:
        row = np.zeros(self.num_classes, dtype=np.float32)
        row[0] = 0.72  # Speech
        row[308] = 0.65  # Horn
        return row

    def close(self) -> None:
        pass


def _stub_labels() -> list[str]:
    names = [f"Class_{i}" for i in range(YAMNET_NUM_CLASSES)]
    names[0] = "Speech"
    names[308] = "Vehicle horn, car horn, honking"
    return names


def _upload_wav(client: TestClient, wav_bytes: bytes, title: str = "Test City") -> str:
    resp = client.post(
        "/api/v1/recordings",
        files={"file": ("city.wav", wav_bytes, "audio/wav")},
        data={"title": title},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/analysis/jobs/{job_id}")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        if body["status"] in ("succeeded", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s.")


def test_acoustic_profile_lifecycle_persistence_and_delete(tmp_path: Path, sample_wav_bytes: bytes) -> None:
    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'p2b.db').as_posix()}",
        storage_root=tmp_path / "storage",
        yamnet_enabled=False,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/api/v1/health").json()
        assert health["yamnet_available"] is False
        assert "disabled" in health["yamnet_status"].lower()

        rec_id = _upload_wav(client, sample_wav_bytes)

        # Before running analysis -> 404
        assert client.get(f"/api/v1/recordings/{rec_id}/analysis/acoustic").status_code == 404
        assert client.get(f"/api/v1/recordings/{rec_id}/analysis/events").status_code == 404

        # Start acoustic profiling
        r_start = client.post(f"/api/v1/recordings/{rec_id}/analysis/acoustic", json={"generate_spectrogram": True})
        assert r_start.status_code == 202, r_start.text
        job = _wait_for_job(client, r_start.json()["id"])
        assert job["status"] == "succeeded", job

        # Retrieve acoustic profile
        r_prof = client.get(f"/api/v1/recordings/{rec_id}/analysis/acoustic")
        assert r_prof.status_code == 200
        prof = r_prof.json()
        assert prof["recording_id"] == rec_id
        assert prof["mel_spectrogram"] is not None
        assert "spectral_centroid" in prof["features"]
        assert prof["features"]["spectral_centroid"]["summary"]["mean"] > 380.0

        # Events endpoint unavailable -> 503
        r_ev_unavail = client.post(f"/api/v1/recordings/{rec_id}/analysis/events")
        assert r_ev_unavail.status_code == 503
        assert r_ev_unavail.json()["error"]["code"] == "MODEL_UNAVAILABLE"

        # Combined endpoint runs acoustic and returns explicit warning about skipped events
        r_comb = client.post(f"/api/v1/recordings/{rec_id}/analysis")
        assert r_comb.status_code == 202
        comb = r_comb.json()
        assert comb["events_job"] is None
        assert len(comb["warnings"]) == 1
        assert _wait_for_job(client, comb["acoustic_job"]["id"])["status"] == "succeeded"

        # Artifacts exist on disk
        analysis_dir = settings.storage_root / "recordings" / rec_id / "analysis"
        assert (analysis_dir / "profile.json").is_file()
        assert (analysis_dir / "mel_spectrogram.json").is_file()

    # Fresh app instance reads persisted DB + storage artifacts cleanly
    app2 = create_app(settings)
    with TestClient(app2) as client2:
        r_reload = client2.get(f"/api/v1/recordings/{rec_id}/analysis/acoustic")
        assert r_reload.status_code == 200
        assert r_reload.json()["recording_id"] == rec_id

        # Delete recording removes DB cascade + storage directory
        assert client2.delete(f"/api/v1/recordings/{rec_id}").status_code == 204
        assert not (settings.storage_root / "recordings" / rec_id).exists()
        assert client2.get(f"/api/v1/recordings/{rec_id}/analysis/acoustic").status_code == 404


def test_events_api_with_stub_runtime_and_error_cases(tmp_path: Path, sample_wav_bytes: bytes) -> None:
    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'events.db').as_posix()}",
        storage_root=tmp_path / "storage",
        yamnet_enabled=True,
    )
    app = create_app(settings)
    app.state.event_engine = YamnetSoundEventEngine(
        runtime=_StubRuntime(),
        labels=_stub_labels(),
        enabled=True,
    )

    with TestClient(app) as client:
        assert client.post("/api/v1/recordings/does-not-exist/analysis/acoustic").status_code == 404
        assert client.post("/api/v1/recordings/does-not-exist/analysis/events").status_code == 404
        assert client.get("/api/v1/analysis/jobs/missing-job").status_code == 404

        rec_id = _upload_wav(client, sample_wav_bytes)
        r_ev = client.post(f"/api/v1/recordings/{rec_id}/analysis/events", json={"threshold": 0.3})
        assert r_ev.status_code == 202
        job = _wait_for_job(client, r_ev.json()["id"])
        assert job["status"] == "succeeded", job

        r_res = client.get(f"/api/v1/recordings/{rec_id}/analysis/events")
        assert r_res.status_code == 200
        body = r_res.json()
        assert body["model_id"] == "google/yamnet"
        assert body["prediction_granularity"] == "frame"
        assert "do not separate" in body["disclaimer"].lower() or "does not" in body["disclaimer"].lower() or "not" in body["disclaimer"].lower()
        assert {e["class_name"] for e in body["events"]} == {
            "Speech",
            "Vehicle horn, car horn, honking",
        }


def test_real_yamnet_missing_model_path_does_not_leak_directory(tmp_path: Path, sample_wav_bytes: bytes) -> None:
    missing = tmp_path / "private_mount" / "yamnet.tflite"
    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'miss.db').as_posix()}",
        storage_root=tmp_path / "storage",
        yamnet_enabled=True,
        yamnet_model_path=missing,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/api/v1/health").json()
        assert health["yamnet_available"] is False
        assert "private_mount" not in health["yamnet_status"]

        rec_id = _upload_wav(client, sample_wav_bytes)
        r_ev = client.post(f"/api/v1/recordings/{rec_id}/analysis/events")
        assert r_ev.status_code == 503
        assert "private_mount" not in r_ev.text


def test_real_yamnet_api_end_to_end(tmp_path: Path, sample_wav_bytes: bytes) -> None:
    model_path = BACKEND_ROOT / "models" / "yamnet" / "yamnet.tflite"
    class_map_path = BACKEND_ROOT / "models" / "yamnet" / "yamnet_class_map.csv"
    if not model_path.is_file():
        return

    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'real.db').as_posix()}",
        storage_root=tmp_path / "storage",
        yamnet_enabled=True,
        yamnet_model_path=model_path,
        yamnet_class_map_path=class_map_path,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/api/v1/health").json()
        assert health["yamnet_available"] is True

        rec_id = _upload_wav(client, sample_wav_bytes)
        r_comb = client.post(f"/api/v1/recordings/{rec_id}/analysis")
        assert r_comb.status_code == 202
        comb = r_comb.json()
        assert comb["events_job"] is not None
        assert _wait_for_job(client, comb["acoustic_job"]["id"])["status"] == "succeeded"
        assert _wait_for_job(client, comb["events_job"]["id"])["status"] == "succeeded"

        r_ev = client.get(f"/api/v1/recordings/{rec_id}/analysis/events")
        assert r_ev.status_code == 200
        body = r_ev.json()
        assert body["metadata"]["runtime"] == "ai-edge-litert-cpu"
        assert body["frame_count"] >= 1


def test_duplicate_active_job_returns_409_and_failed_job_reported(
    tmp_path: Path, sample_wav_bytes: bytes
) -> None:
    import threading

    from serein.audio.engines.analysis_scipy import ScipyAcousticAnalysisEngine
    from serein.core.exceptions import AnalysisError

    entered = threading.Event()
    release = threading.Event()

    class _SlowAcousticEngine(ScipyAcousticAnalysisEngine):
        def analyze_buffer(self, buffer, recording_id, request=None):
            entered.set()
            release.wait(timeout=5.0)
            return super().analyze_buffer(buffer, recording_id, request)

    class _FailingAcousticEngine(ScipyAcousticAnalysisEngine):
        def analyze_buffer(self, buffer, recording_id, request=None):
            raise AnalysisError("Synthetic engine failure.", code="ANALYSIS_ERROR")

    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'dup.db').as_posix()}",
        storage_root=tmp_path / "storage",
        yamnet_enabled=False,
    )
    app = create_app(settings)
    app.state.acoustic_engine = _SlowAcousticEngine()

    with TestClient(app) as client:
        rec_id = _upload_wav(client, sample_wav_bytes)
        r1 = client.post(f"/api/v1/recordings/{rec_id}/analysis/acoustic")
        assert r1.status_code == 202
        assert entered.wait(timeout=3.0)

        r2 = client.post(f"/api/v1/recordings/{rec_id}/analysis/acoustic")
        assert r2.status_code == 409
        assert r2.json()["error"]["code"] == "JOB_ALREADY_RUNNING"

        release.set()
        assert _wait_for_job(client, r1.json()["id"])["status"] == "succeeded"

        # Now verify failed job reporting
        app.state.acoustic_engine = _FailingAcousticEngine()
        r3 = client.post(f"/api/v1/recordings/{rec_id}/analysis/acoustic")
        assert r3.status_code == 202
        failed_job = _wait_for_job(client, r3.json()["id"])
        assert failed_job["status"] == "failed"
        assert "Synthetic engine failure" in (failed_job["error_message"] or "")


def test_stale_spectrogram_deleted_and_strict_schema_validation(
    tmp_path: Path, sample_wav_bytes: bytes
) -> None:
    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'spec.db').as_posix()}",
        storage_root=tmp_path / "storage",
        yamnet_enabled=False,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        rec_id = _upload_wav(client, sample_wav_bytes)
        mel_file = settings.storage_root / "recordings" / rec_id / "analysis" / "mel_spectrogram.json"

        r1 = client.post(
            f"/api/v1/recordings/{rec_id}/analysis/acoustic",
            json={"generate_spectrogram": True},
        )
        assert _wait_for_job(client, r1.json()["id"])["status"] == "succeeded"
        assert mel_file.is_file()

        r2 = client.post(
            f"/api/v1/recordings/{rec_id}/analysis/acoustic",
            json={"generate_spectrogram": False},
        )
        assert _wait_for_job(client, r2.json()["id"])["status"] == "succeeded"
        assert not mel_file.exists(), "Stale mel_spectrogram.json was not cleaned up."
        assert client.get(f"/api/v1/recordings/{rec_id}/analysis/acoustic").json()["mel_spectrogram"] is None

        # Strict schema checks (L-05, H-01, L-03)
        assert client.post(f"/api/v1/recordings/{rec_id}/analysis/acoustic", json={"typo": 1}).status_code == 422
        assert client.post(f"/api/v1/recordings/{rec_id}/analysis/acoustic", json={"n_fft": 1000}).status_code == 422
        assert (
            client.post(
                f"/api/v1/recordings/{rec_id}/analysis/acoustic",
                json={"n_fft": 8192, "hop_length": 64},
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"/api/v1/recordings/{rec_id}/analysis/events",
                json={"threshold": 0.2, "release_threshold": 0.5},
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"/api/v1/recordings/{rec_id}/analysis/events",
                json={"smoothing_window_frames": 2},
            ).status_code
            == 422
        )


def test_events_pagination_and_filtering(tmp_path: Path, sample_wav_bytes: bytes) -> None:
    class _MultiEventRuntime:
        runtime_name = "stub-multi"
        input_length = YAMNET_WINDOW_SAMPLES
        num_classes = YAMNET_NUM_CLASSES

        def predict_frame(self, waveform_1d_f32: np.ndarray) -> np.ndarray:
            row = np.zeros(self.num_classes, dtype=np.float32)
            row[0] = 0.8
            row[300] = 0.7
            row[308] = 0.9
            return row

        def close(self) -> None:
            pass

    labels = _stub_labels()
    labels[300] = "Vehicle"
    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'page.db').as_posix()}",
        storage_root=tmp_path / "storage",
        yamnet_enabled=True,
    )
    app = create_app(settings)
    app.state.event_engine = YamnetSoundEventEngine(
        runtime=_MultiEventRuntime(),
        labels=labels,
        enabled=True,
    )
    with TestClient(app) as client:
        rec_id = _upload_wav(client, sample_wav_bytes)
        r = client.post(f"/api/v1/recordings/{rec_id}/analysis/events", json={"threshold": 0.3})
        assert _wait_for_job(client, r.json()["id"])["status"] == "succeeded"

        p1 = client.get(f"/api/v1/recordings/{rec_id}/analysis/events?limit=2&offset=0").json()
        assert p1["total_events"] == 3
        assert len(p1["events"]) == 2
        assert p1["has_more"] is True
        assert p1["events_truncated"] is True
        assert p1["limit"] == 2 and p1["offset"] == 0

        p2 = client.get(f"/api/v1/recordings/{rec_id}/analysis/events?limit=2&offset=2").json()
        assert p2["total_events"] == 3
        assert len(p2["events"]) == 1
        assert p2["has_more"] is False
        assert p2["events_truncated"] is True

        pf = client.get(f"/api/v1/recordings/{rec_id}/analysis/events?class_name=Vehicle").json()
        assert pf["total_events"] == 1
        assert pf["events"][0]["class_name"] == "Vehicle"

        # Page size > 500 rejected
        assert client.get(f"/api/v1/recordings/{rec_id}/analysis/events?limit=501").status_code == 422


def test_delete_during_running_job_cancels_cleanly_without_error_logs(
    tmp_path: Path, sample_wav_bytes: bytes, caplog
) -> None:
    import logging
    import threading

    from serein.audio.engines.analysis_scipy import ScipyAcousticAnalysisEngine

    entered = threading.Event()
    release = threading.Event()

    class _BlockingAcoustic(ScipyAcousticAnalysisEngine):
        def analyze_buffer(self, buffer, recording_id, request=None):
            entered.set()
            release.wait(timeout=5.0)
            return super().analyze_buffer(buffer, recording_id, request)

    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'cancel.db').as_posix()}",
        storage_root=tmp_path / "storage",
        yamnet_enabled=False,
    )
    app = create_app(settings)
    app.state.acoustic_engine = _BlockingAcoustic()

    with caplog.at_level(logging.ERROR), TestClient(app) as client:
        rec_id = _upload_wav(client, sample_wav_bytes)
        r = client.post(f"/api/v1/recordings/{rec_id}/analysis/acoustic")
        assert r.status_code == 202
        job_id = r.json()["id"]
        assert entered.wait(timeout=3.0)

        assert client.delete(f"/api/v1/recordings/{rec_id}").status_code == 204
        release.set()
        time.sleep(0.35)

        assert not (settings.storage_root / "recordings" / rec_id).exists()
        assert client.get(f"/api/v1/analysis/jobs/{job_id}").status_code == 404

    error_logs = [rec for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert error_logs == [], f"Unexpected ERROR logs during cancellation: {[r.message for r in error_logs]}"


