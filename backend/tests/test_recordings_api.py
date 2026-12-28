import hashlib
import io
import wave
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select

from serein.core.config import Settings
from serein.db.models import AudioMetadata, ProcessingJob, Recording
from serein.main import create_app


def test_upload_valid_wav_preserves_original_and_persists_db(
    client: TestClient,
    test_settings: Settings,
    sample_wav_bytes: bytes,
    require_ffmpeg: None,
) -> None:
    response = client.post(
        "/api/v1/recordings",
        files={"file": ("rain_recording.wav", sample_wav_bytes, "audio/wav")},
        data={"title": "Rain Outside"},
    )
    assert response.status_code == 201
    body = response.json()

    recording_id = body["id"]
    assert body["title"] == "Rain Outside"
    assert body["original_filename"] == "rain_recording.wav"
    assert body["status"] == "ready"
    assert body["sha256_hash"] == hashlib.sha256(sample_wav_bytes).hexdigest()
    assert body["metadata"]["sample_rate_hz"] == 22050
    assert body["metadata"]["channels"] == 1
    assert body["metadata"]["canonical_codec"] == "pcm_s16le"
    assert body["metadata"]["canonical_sample_rate_hz"] == 44100
    assert body["metadata"]["canonical_bit_depth"] == 16
    assert body["latest_job"]["status"] == "succeeded"
    assert body["waveform"]["bin_count"] == test_settings.waveform_peaks_bins

    # Original file is preserved byte-for-byte in storage
    original_resp = client.get(f"/api/v1/recordings/{recording_id}/audio?variant=original")
    assert original_resp.status_code == 200
    assert original_resp.content == sample_wav_bytes

    # Canonical playback WAV is valid 16-bit PCM WAV at 44100 Hz and supports Range requests
    canonical_resp = client.get(f"/api/v1/recordings/{recording_id}/audio")
    assert canonical_resp.status_code == 200
    assert canonical_resp.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(canonical_resp.content), "rb") as wf:
        assert wf.getframerate() == 44100
        assert wf.getsampwidth() == 2
        assert wf.getnchannels() == 1

    range_resp = client.get(
        f"/api/v1/recordings/{recording_id}/audio",
        headers={"Range": "bytes=0-1023"},
    )
    assert range_resp.status_code == 206
    assert len(range_resp.content) == 1024

    # Retrieve single and list
    detail_resp = client.get(f"/api/v1/recordings/{recording_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["id"] == recording_id

    list_resp = client.get("/api/v1/recordings")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1
    assert list_resp.json()["items"][0]["id"] == recording_id

    # Verify DB persistence across a fresh app instance pointing at the same SQLite DB
    reloaded_app = create_app(test_settings)
    with reloaded_app.state.session_factory() as session:
        rec = session.get(Recording, recording_id)
        assert rec is not None
        meta = session.scalars(
            select(AudioMetadata).where(AudioMetadata.recording_id == recording_id)
        ).first()
        assert meta is not None
        job = session.scalars(
            select(ProcessingJob).where(ProcessingJob.recording_id == recording_id)
        ).first()
        assert job is not None
        assert job.status == "succeeded"

    # Delete removes DB row and stored files
    del_resp = client.delete(f"/api/v1/recordings/{recording_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/api/v1/recordings/{recording_id}").status_code == 404
    assert not (test_settings.storage_root / "recordings" / recording_id).exists()


def test_upload_valid_mp3_flac_and_m4a(
    client: TestClient,
    sample_mp3_bytes: bytes,
    sample_flac_bytes: bytes,
    sample_m4a_bytes: bytes,
) -> None:
    uploads = [
        ("street.mp3", sample_mp3_bytes, "audio/mpeg", "mp3"),
        ("machinery.flac", sample_flac_bytes, "audio/flac", "flac"),
        ("indoor.m4a", sample_m4a_bytes, "audio/mp4", "aac"),
    ]
    for filename, payload, mime, expected_codec in uploads:
        resp = client.post(
            "/api/v1/recordings",
            files={"file": (filename, payload, mime)},
        )
        assert resp.status_code == 201, resp.text
        data = resp.json()
        assert data["metadata"]["codec_name"] == expected_codec
        assert data["metadata"]["canonical_codec"] == "pcm_s16le"
        assert data["metadata"]["canonical_sample_rate_hz"] == 44100
        assert data["sha256_hash"] == hashlib.sha256(payload).hexdigest()

        orig = client.get(f"/api/v1/recordings/{data['id']}/audio?variant=original")
        assert orig.status_code == 200
        assert orig.content == payload


def test_upload_rejections_return_consistent_error_envelope(
    client: TestClient,
    test_settings: Settings,
    require_ffmpeg: None,
) -> None:
    # Unsupported extension
    bad_ext = client.post(
        "/api/v1/recordings",
        files={"file": ("document.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert bad_ext.status_code == 415
    assert bad_ext.json()["error"]["code"] == "UNSUPPORTED_AUDIO_FORMAT"

    # Corrupted audio
    corrupt = client.post(
        "/api/v1/recordings",
        files={"file": ("corrupt.mp3", b"ID3\x03\x00\x00garbage-frames-here", "audio/mpeg")},
    )
    assert corrupt.status_code == 422
    assert "error" in corrupt.json()

    # Oversized upload
    oversized_bytes = b"RIFF" + (b"\x00" * (test_settings.max_upload_bytes + 1))
    too_big = client.post(
        "/api/v1/recordings",
        files={"file": ("big.wav", oversized_bytes, "audio/wav")},
    )
    assert too_big.status_code == 413
    assert too_big.json()["error"]["code"] == "FILE_TOO_LARGE"

    # Missing recording
    missing = client.get("/api/v1/recordings/non-existent-id")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "RECORDING_NOT_FOUND"

    # Ensure rejected uploads left zero DB rows or stored directories
    assert client.get("/api/v1/recordings").json()["total"] == 0
    recordings_dir = Path(test_settings.storage_root) / "recordings"
    assert not recordings_dir.exists() or list(recordings_dir.iterdir()) == []
