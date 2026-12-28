from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_prefix="SEREIN_",
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "SEREIN API"
    app_env: str = "development"
    debug: bool = False

    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    database_url: str = f"sqlite:///{(BACKEND_ROOT / 'data' / 'serein.db').as_posix()}"
    storage_root: Path = BACKEND_ROOT / "data" / "storage"

    max_upload_bytes: int = 50 * 1024 * 1024  # 50 MiB
    min_duration_seconds: float = 0.1
    max_duration_seconds: float = 600.0  # 10 minutes
    upload_chunk_bytes: int = 1024 * 1024  # 1 MiB

    canonical_sample_rate_hz: int = 44100
    canonical_max_channels: int = 2
    waveform_peaks_bins: int = 800

    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
    ffmpeg_timeout_seconds: int = 120

    max_concurrent_jobs: int = 2

    # Phase 2B: Acoustic profiling & YAMNet event detection
    yamnet_enabled: bool = True
    yamnet_model_path: Path = BACKEND_ROOT / "models" / "yamnet" / "yamnet.tflite"
    yamnet_class_map_path: Path = BACKEND_ROOT / "models" / "yamnet" / "yamnet_class_map.csv"
    yamnet_expected_sha256: str | None = None
    analysis_max_frame_bins: int = 240
    spectrogram_n_mels: int = 64
    spectrogram_max_frames: int = 300

    @field_validator("yamnet_expected_sha256", mode="before")
    @classmethod
    def _normalize_sha256(cls, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip().upper()
        if not text:
            return None
        if len(text) != 64 or any(c not in "0123456789ABCDEF" for c in text):
            raise ValueError("yamnet_expected_sha256 must be a 64-character hexadecimal SHA-256 digest.")
        return text

    @field_validator("yamnet_model_path", "yamnet_class_map_path", mode="after")
    @classmethod
    def _resolve_model_path(cls, value: Path) -> Path:
        if not value.is_absolute():
            return (BACKEND_ROOT / value).resolve()
        return value.resolve()

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        if isinstance(value, list):
            return [str(origin).strip() for origin in value if str(origin).strip()]
        raise ValueError("cors_origins must be a list or comma-separated string")

    @field_validator("storage_root", mode="after")
    @classmethod
    def _resolve_storage_root(cls, value: Path) -> Path:
        if not value.is_absolute():
            return (BACKEND_ROOT / value).resolve()
        return value.resolve()

    @field_validator("ffmpeg_path", "ffprobe_path", mode="before")
    @classmethod
    def _blank_to_none(cls, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @property
    def sqlite_db_path(self) -> Path | None:
        prefix = "sqlite:///"
        if not self.database_url.startswith(prefix):
            return None
        raw = self.database_url[len(prefix) :]
        if not raw or raw == ":memory:":
            return None
        path = Path(raw)
        if not path.is_absolute():
            path = (BACKEND_ROOT / path).resolve()
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
