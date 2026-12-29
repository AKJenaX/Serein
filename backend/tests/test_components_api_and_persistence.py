import json
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from serein.audio.engines.events_yamnet import (
    YAMNET_NUM_CLASSES,
    YAMNET_WINDOW_SAMPLES,
    YamnetSoundEventEngine,
)
from serein.core.config import BACKEND_ROOT, Settings
from serein.main import create_app


class _MultiCategoryRuntime:
    runtime_name = "stub-p2c"
    input_length = YAMNET_WINDOW_SAMPLES
    num_classes = YAMNET_NUM_CLASSES

    def predict_frame(self, waveform_1d_f32: np.ndarray) -> np.ndarray:
        row = np.zeros(self.num_classes, dtype=np.float32)
        row[0] = 0.82  # Speech (human_activity)
        row[301] = 0.72  # Car (transportation)
        row[310] = 0.61  # Truck (transportation - distinct label!)
        row[407] = 0.78  # Air conditioning (mechanical)
        return row

    def close(self) -> None:
        pass


def _labels() -> list[str]:
    names = [f"Class_{i}" for i in range(YAMNET_NUM_CLASSES)]
    names[0] = "Speech"
    names[301] = "Car"
    names[310] = "Truck"
    names[407] = "Air conditioning"
    return names


def _upload_wav(client: TestClient, wav_bytes: bytes) -> str:
    resp = client.post(
        "/api/v1/recordings",
        files={"file": ("room.wav", wav_bytes, "audio/wav")},
        data={"title": "Open Window"},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        body = client.get(f"/api/v1/analysis/jobs/{job_id}").json()
        if body["status"] in ("succeeded", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out.")


def test_components_end_to_end_filters_pagination_idempotency_and_cascade(
    tmp_path: Path, sample_wav_bytes: bytes
) -> None:
    db_path = tmp_path / "p2c.db"
    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{db_path.as_posix()}",
        storage_root=tmp_path / "storage",
        yamnet_enabled=True,
    )
    app = create_app(settings)
    app.state.event_engine = YamnetSoundEventEngine(
        runtime=_MultiCategoryRuntime(),
        labels=_labels(),
        enabled=True,
    )

    with TestClient(app) as client:
        rec_id = _upload_wav(client, sample_wav_bytes)
        r_ev = client.post(f"/api/v1/recordings/{rec_id}/analysis/events", json={"threshold": 0.3})
        assert r_ev.status_code == 202
        job_id = r_ev.json()["id"]
        assert _wait_job(client, job_id)["status"] == "succeeded"

        # Event detection GET exposes job_id cleanly
        ev_body = client.get(f"/api/v1/recordings/{rec_id}/analysis/events").json()
        assert ev_body["job_id"] == job_id

        # Artifact exists on disk
        comp_art = settings.storage_root / "recordings" / rec_id / "analysis" / "components.json"
        assert comp_art.is_file()
        art_data = json.loads(comp_art.read_text(encoding="utf-8"))
        assert art_data["enrichment_status"] == "succeeded"
        assert art_data["total_components"] == 4

        # Full component list + scientific disclaimer
        body = client.get(f"/api/v1/analysis/jobs/{job_id}/components").json()
        assert body["enrichment_status"] == "succeeded"
        assert body["total_components"] == 4
        assert "time_window_mixture" in body["disclaimer"]
        labels = {c["label"] for c in body["components"]}
        # Car and Truck remain DISTINCT despite sharing 'transportation'!
        assert labels == {"Speech", "Car", "Truck", "Air conditioning"}
        for comp in body["components"]:
            assert comp["acoustic_characteristics"]["measurement_scope"] == "time_window_mixture"
            assert comp["provenance"]["separation_available"] is False
            assert comp["confidence"]["is_calibrated_probability"] is False

        # Category filter
        tr = client.get(f"/api/v1/analysis/jobs/{job_id}/components?category=transportation").json()
        assert tr["total_components"] == 2
        assert {c["label"] for c in tr["components"]} == {"Car", "Truck"}

        # Confidence filter
        hi = client.get(f"/api/v1/analysis/jobs/{job_id}/components?min_confidence=0.75").json()
        assert hi["total_components"] >= 1
        assert all(c["confidence"]["aggregated_score"] >= 0.75 for c in hi["components"])

        # Pagination
        p1 = client.get(f"/api/v1/analysis/jobs/{job_id}/components?limit=2&offset=0").json()
        p2 = client.get(f"/api/v1/analysis/jobs/{job_id}/components?limit=2&offset=2").json()
        assert p1["total_components"] == 4 and len(p1["components"]) == 2 and p1["has_more"] is True
        assert p2["total_components"] == 4 and len(p2["components"]) == 2 and p2["has_more"] is False
        assert {c["label"] for c in p1["components"]}.isdisjoint({c["label"] for c in p2["components"]})

        # Time-range filter
        tf = client.get(f"/api/v1/analysis/jobs/{job_id}/components?start_s=0.1&end_s=0.8").json()
        assert tf["total_components"] == 4
        tf_empty = client.get(f"/api/v1/analysis/jobs/{job_id}/components?start_s=50.0&end_s=60.0").json()
        assert tf_empty["total_components"] == 0 and tf_empty["components"] == []

        # Validation & error cases
        assert client.get("/api/v1/analysis/jobs/missing-id/components").status_code == 404
        assert client.get(f"/api/v1/analysis/jobs/{job_id}/components?category=bogus").status_code == 422
        assert client.get(f"/api/v1/analysis/jobs/{job_id}/components?start_s=5.0&end_s=2.0").status_code == 422
        assert client.get(f"/api/v1/analysis/jobs/{job_id}/components?start_s=1.0&end_s=1.0").status_code == 422
        assert client.get(f"/api/v1/analysis/jobs/{job_id}/components?limit=201").status_code == 422
        for non_finite_qs in (
            "min_confidence=NaN",
            "min_confidence=Infinity",
            "start_s=NaN",
            "start_s=Infinity",
            "start_s=-Infinity",
            "end_s=NaN",
            "end_s=Infinity",
            "end_s=-Infinity",
        ):
            assert (
                client.get(f"/api/v1/analysis/jobs/{job_id}/components?{non_finite_qs}").status_code
                == 422
            ), f"Expected 422 for {non_finite_qs}"

        # Wrong job type -> 422
        r_ac = client.post(f"/api/v1/recordings/{rec_id}/analysis/acoustic")
        assert _wait_job(client, r_ac.json()["id"])["status"] == "succeeded"
        assert client.get(f"/api/v1/analysis/jobs/{r_ac.json()['id']}/components").status_code == 422

        # Re-running event detection supersedes old job -> old job returns 404 DETECTION_NOT_FOUND
        r_ev2 = client.post(f"/api/v1/recordings/{rec_id}/analysis/events", json={"threshold": 0.3})
        job_id2 = r_ev2.json()["id"]
        assert _wait_job(client, job_id2)["status"] == "succeeded"
        assert client.get(f"/api/v1/analysis/jobs/{job_id}/components").status_code == 404
        assert client.get(f"/api/v1/analysis/jobs/{job_id2}/components").json()["total_components"] == 4

        # Zero duplicate rows in SQLite
        eng = create_engine(f"sqlite:///{db_path.as_posix()}")
        with eng.connect() as conn:
            assert conn.execute(text("SELECT count(*) FROM component_enrichments")).scalar() == 1
            assert conn.execute(text("SELECT count(*) FROM acoustic_components")).scalar() == 4
            assert conn.execute(text("PRAGMA foreign_key_check")).fetchall() == []

        # Delete recording cascades cleanly
        assert client.delete(f"/api/v1/recordings/{rec_id}").status_code == 204
        with eng.connect() as conn:
            assert conn.execute(text("SELECT count(*) FROM component_enrichments")).scalar() == 0
            assert conn.execute(text("SELECT count(*) FROM acoustic_components")).scalar() == 0
            assert conn.execute(text("PRAGMA foreign_key_check")).fetchall() == []
        eng.dispose()


def test_fault_isolation_preserves_phase2b_events_when_enrichment_fails(
    tmp_path: Path, sample_wav_bytes: bytes, monkeypatch
) -> None:
    import serein.services.component_service as comp_mod

    def _boom(*args, **kwargs):
        raise RuntimeError(r"C:\secret\host\characterizer_boom")

    monkeypatch.setattr(comp_mod, "characterize_components_from_file", _boom)

    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'fault.db').as_posix()}",
        storage_root=tmp_path / "storage",
        yamnet_enabled=True,
    )
    app = create_app(settings)
    app.state.event_engine = YamnetSoundEventEngine(
        runtime=_MultiCategoryRuntime(),
        labels=_labels(),
        enabled=True,
    )

    with TestClient(app) as client:
        rec_id = _upload_wav(client, sample_wav_bytes)
        r_ev = client.post(f"/api/v1/recordings/{rec_id}/analysis/events", json={"threshold": 0.3})
        job_id = r_ev.json()["id"]
        job = _wait_job(client, job_id)
        # Base Phase 2B detection SUCCEEDS despite enrichment crash!
        assert job["status"] == "succeeded"
        assert client.get(f"/api/v1/recordings/{rec_id}/analysis/events").json()["total_events"] == 4

        # Components endpoint reports explicit failed state with NO host path disclosure
        cb = client.get(f"/api/v1/analysis/jobs/{job_id}/components").json()
        assert cb["enrichment_status"] == "failed"
        assert cb["components"] == []
        assert "secret" not in str(cb).lower()


def test_stale_components_artifact_removed_and_delete_failure_logged(
    tmp_path: Path, sample_wav_bytes: bytes, monkeypatch, caplog
) -> None:
    import logging

    import serein.services.component_service as comp_mod

    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'stale_comp.db').as_posix()}",
        storage_root=tmp_path / "storage",
        yamnet_enabled=True,
    )
    app = create_app(settings)
    app.state.event_engine = YamnetSoundEventEngine(
        runtime=_MultiCategoryRuntime(),
        labels=_labels(),
        enabled=True,
    )

    with caplog.at_level(logging.WARNING), TestClient(app) as client:
        rec_id = _upload_wav(client, sample_wav_bytes)
        analysis_dir = settings.storage_root / "recordings" / rec_id / "analysis"
        comp_file = analysis_dir / "components.json"
        events_file = analysis_dir / "events.json"

        # Run 1 succeeds -> writes both components.json and events.json
        r1 = client.post(f"/api/v1/recordings/{rec_id}/analysis/events", json={"threshold": 0.3})
        j1 = r1.json()["id"]
        assert _wait_job(client, j1)["status"] == "succeeded"
        assert comp_file.is_file() and events_file.is_file()

        # Run 2 fails during characterization -> stale components.json removed; events.json intact
        def _boom(*args, **kwargs):
            raise RuntimeError("char boom")

        monkeypatch.setattr(comp_mod, "characterize_components_from_file", _boom)
        r2 = client.post(f"/api/v1/recordings/{rec_id}/analysis/events", json={"threshold": 0.3})
        j2 = r2.json()["id"]
        assert _wait_job(client, j2)["status"] == "succeeded"
        assert not comp_file.exists(), "Stale components.json was not deleted after failed enrichment."
        assert events_file.is_file(), "Unrelated events.json must remain untouched."
        assert client.get(f"/api/v1/analysis/jobs/{j2}/components").json()["enrichment_status"] == "failed"

        # Run 3: simulate cleanup delete failure -> original failure preserved & warning logged
        orig_del = app.state.storage.delete

        def _locked_del(key: str) -> None:
            raise OSError("locked artifact")

        app.state.storage.delete = _locked_del
        r3 = client.post(f"/api/v1/recordings/{rec_id}/analysis/events", json={"threshold": 0.3})
        j3 = r3.json()["id"]
        assert _wait_job(client, j3)["status"] == "succeeded"
        app.state.storage.delete = orig_del
        assert client.get(f"/api/v1/analysis/jobs/{j3}/components").json()["enrichment_status"] == "failed"

    assert any("Failed to delete stale component artifact" in rec.message for rec in caplog.records)


def test_real_yamnet_phase2c_components_end_to_end(tmp_path: Path, sample_wav_bytes: bytes) -> None:
    model_path = BACKEND_ROOT / "models" / "yamnet" / "yamnet.tflite"
    class_map_path = BACKEND_ROOT / "models" / "yamnet" / "yamnet_class_map.csv"
    if not model_path.is_file():
        return

    settings = Settings(
        app_env="test",
        database_url=f"sqlite:///{(tmp_path / 'real2c.db').as_posix()}",
        storage_root=tmp_path / "storage",
        yamnet_enabled=True,
        yamnet_model_path=model_path,
        yamnet_class_map_path=class_map_path,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        rec_id = _upload_wav(client, sample_wav_bytes)
        r_ev = client.post(f"/api/v1/recordings/{rec_id}/analysis/events", json={"threshold": 0.15})
        job_id = r_ev.json()["id"]
        assert _wait_job(client, job_id)["status"] == "succeeded"

        res = client.get(f"/api/v1/analysis/jobs/{job_id}/components")
        assert res.status_code == 200
        body = res.json()
        assert body["enrichment_status"] == "succeeded"
        assert body["total_components"] >= 1
        assert body["components"][0]["acoustic_characteristics"]["measurement_scope"] == "time_window_mixture"
