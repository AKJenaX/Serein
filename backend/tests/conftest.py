import shutil
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from serein.core.config import Settings
from serein.main import create_app
from tests.fixtures import (
    generate_flac_bytes,
    generate_m4a_bytes,
    generate_mp3_bytes,
    generate_sine_wav_bytes,
)


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    db_path = tmp_path / "test_serein.db"
    return Settings(
        app_env="test",
        debug=True,
        database_url=f"sqlite:///{db_path.as_posix()}",
        storage_root=tmp_path / "storage",
        max_upload_bytes=1024 * 1024,  # 1 MiB for fast oversized tests
        min_duration_seconds=0.1,
        max_duration_seconds=30.0,
        canonical_sample_rate_hz=44100,
        canonical_max_channels=2,
        waveform_peaks_bins=200,
    )


@pytest.fixture
def client(test_settings: Settings) -> Generator[TestClient, None, None]:
    app = create_app(test_settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def require_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.fail("FFmpeg and FFprobe must be installed and available on PATH for ingestion tests.")


@pytest.fixture
def sample_wav_bytes() -> bytes:
    return generate_sine_wav_bytes(
        duration_seconds=1.2, sample_rate_hz=22050, channels=1, frequency_hz=440.0, amplitude=0.6
    )


@pytest.fixture
def sample_mp3_bytes(tmp_path: Path, require_ffmpeg: None) -> bytes:
    return generate_mp3_bytes(tmp_path, duration_seconds=1.2)


@pytest.fixture
def sample_flac_bytes(tmp_path: Path, require_ffmpeg: None) -> bytes:
    return generate_flac_bytes(tmp_path, duration_seconds=1.0)


@pytest.fixture
def sample_m4a_bytes(tmp_path: Path, require_ffmpeg: None) -> bytes:
    return generate_m4a_bytes(tmp_path, duration_seconds=1.0)
