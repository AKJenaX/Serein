from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from serein.db.models import AudioMetadata, ProcessingJob, Recording


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = {}


class ErrorResponse(BaseModel):
    error: ErrorBody


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    environment: str
    database_ready: bool
    storage_ready: bool
    ffmpeg_available: bool
    ffprobe_available: bool
    ffmpeg_version: str | None = None
    ffprobe_version: str | None = None
    yamnet_available: bool = False
    yamnet_status: str | None = None


class AudioMetadataResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    format_name: str
    codec_name: str
    duration_seconds: float
    sample_rate_hz: int
    channels: int
    channel_layout: str | None = None
    bit_depth: int | None = None
    bit_rate_bps: int | None = None
    sample_count: int | None = None

    canonical_codec: str | None = None
    canonical_sample_rate_hz: int | None = None
    canonical_channels: int | None = None
    canonical_bit_depth: int | None = None
    canonical_size_bytes: int | None = None

    peak_dbfs: float | None = None
    rms_dbfs: float | None = None


class ProcessingJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    job_type: str
    status: str
    stage: str
    progress_pct: int
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class WaveformResponse(BaseModel):
    bin_count: int
    duration_seconds: float
    sample_rate_hz: int
    channels: int
    peak_dbfs: float | None = None
    rms_dbfs: float | None = None
    peaks: list[list[float]]


class RecordingSummaryResponse(BaseModel):
    id: str
    title: str
    original_filename: str
    extension: str
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    status: str
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    audio_url: str
    original_audio_url: str
    metadata: AudioMetadataResponse | None = None
    latest_job: ProcessingJobResponse | None = None


class RecordingDetailResponse(RecordingSummaryResponse):
    waveform: WaveformResponse | None = None


class RecordingListResponse(BaseModel):
    items: list[RecordingSummaryResponse]
    total: int
    limit: int
    offset: int


def build_recording_summary(
    recording: Recording,
    latest_job: ProcessingJob | None,
) -> RecordingSummaryResponse:
    meta: AudioMetadata | None = recording.audio_metadata
    return RecordingSummaryResponse(
        id=recording.id,
        title=recording.title,
        original_filename=recording.original_filename,
        extension=recording.extension,
        mime_type=recording.mime_type,
        file_size_bytes=recording.file_size_bytes,
        sha256_hash=recording.sha256_hash,
        status=recording.status,
        error_message=recording.error_message,
        created_at=recording.created_at,
        updated_at=recording.updated_at,
        audio_url=f"/api/v1/recordings/{recording.id}/audio?variant=canonical",
        original_audio_url=f"/api/v1/recordings/{recording.id}/audio?variant=original",
        metadata=AudioMetadataResponse.model_validate(meta) if meta is not None else None,
        latest_job=ProcessingJobResponse.model_validate(latest_job)
        if latest_job is not None
        else None,
    )


def build_recording_detail(
    recording: Recording,
    latest_job: ProcessingJob | None,
    waveform: dict[str, Any] | None,
) -> RecordingDetailResponse:
    summary = build_recording_summary(recording, latest_job)
    return RecordingDetailResponse(
        **summary.model_dump(),
        waveform=WaveformResponse.model_validate(waveform) if waveform is not None else None,
    )
