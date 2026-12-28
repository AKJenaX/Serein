from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile, status
from fastapi.responses import FileResponse

from serein.api.deps import get_recording_service
from serein.api.schemas import (
    ErrorResponse,
    RecordingDetailResponse,
    RecordingListResponse,
    build_recording_detail,
    build_recording_summary,
)
from serein.domain.models import AudioVariant
from serein.services.recordings import RecordingService

router = APIRouter(prefix="/recordings", tags=["recordings"])


@router.post(
    "",
    response_model=RecordingDetailResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def create_recording(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    service: RecordingService = Depends(get_recording_service),
) -> RecordingDetailResponse:
    recording, job, waveform = service.ingest_upload(
        source=file.file,
        filename=file.filename,
        content_type=file.content_type,
        title=title,
    )
    return build_recording_detail(recording, job, waveform)


@router.get("", response_model=RecordingListResponse)
def list_recordings(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: RecordingService = Depends(get_recording_service),
) -> RecordingListResponse:
    rows, total = service.list_recordings(limit=limit, offset=offset)
    return RecordingListResponse(
        items=[build_recording_summary(rec, job) for rec, job in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{recording_id}",
    response_model=RecordingDetailResponse,
    responses={404: {"model": ErrorResponse}},
)
def get_recording(
    recording_id: str,
    service: RecordingService = Depends(get_recording_service),
) -> RecordingDetailResponse:
    recording, job, waveform = service.get_recording(recording_id)
    return build_recording_detail(recording, job, waveform)


@router.get(
    "/{recording_id}/audio",
    responses={404: {"model": ErrorResponse}},
)
def get_recording_audio(
    recording_id: str,
    variant: AudioVariant = Query(default=AudioVariant.CANONICAL),
    service: RecordingService = Depends(get_recording_service),
) -> FileResponse:
    file_path, media_type, filename = service.get_audio_file(recording_id, variant)
    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=filename,
        content_disposition_type="inline",
    )


@router.delete(
    "/{recording_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": ErrorResponse}},
)
def delete_recording(
    recording_id: str,
    service: RecordingService = Depends(get_recording_service),
) -> Response:
    service.delete_recording(recording_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
