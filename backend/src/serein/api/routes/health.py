from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from serein import __version__
from serein.api.deps import (
    get_app_settings,
    get_db_session,
    get_event_engine,
    get_ffmpeg_client,
    get_storage,
)
from serein.api.schemas import HealthResponse
from serein.audio.engines.events_yamnet import YamnetSoundEventEngine
from serein.audio.ffmpeg import FFmpegClient
from serein.core.config import Settings
from serein.storage.base import StorageBackend

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    response: Response,
    settings: Settings = Depends(get_app_settings),
    session: Session = Depends(get_db_session),
    storage: StorageBackend = Depends(get_storage),
    ffmpeg_client: FFmpegClient = Depends(get_ffmpeg_client),
    event_engine: YamnetSoundEventEngine = Depends(get_event_engine),
) -> HealthResponse:
    database_ready = False
    try:
        session.execute(text("SELECT 1"))
        database_ready = True
    except Exception:
        database_ready = False

    storage_ready = False
    try:
        root = storage.resolve_path(".")
        storage_ready = root.is_dir()
    except Exception:
        # resolve_path rejects empty/'.' keys; check underlying root_dir if exposed
        root_dir = getattr(storage, "root_dir", None)
        storage_ready = bool(root_dir and root_dir.is_dir())

    ffmpeg_info = ffmpeg_client.check_availability()
    yamnet_info = event_engine.get_status()
    healthy = (
        database_ready
        and storage_ready
        and bool(ffmpeg_info["ffmpeg_available"])
        and bool(ffmpeg_info["ffprobe_available"])
    )

    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="ok" if healthy else "degraded",
        service=settings.app_name,
        version=__version__,
        environment=settings.app_env,
        database_ready=database_ready,
        storage_ready=storage_ready,
        ffmpeg_available=bool(ffmpeg_info["ffmpeg_available"]),
        ffprobe_available=bool(ffmpeg_info["ffprobe_available"]),
        ffmpeg_version=ffmpeg_info["ffmpeg_version"],
        ffprobe_version=ffmpeg_info["ffprobe_version"],
        yamnet_available=bool(yamnet_info.get("available")),
        yamnet_status="available" if yamnet_info.get("available") else str(yamnet_info.get("reason") or "unavailable"),
    )
