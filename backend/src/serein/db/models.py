from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from serein.db.base import Base
from serein.domain.models import JobStatus, JobType, RecordingStatus


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Recording(Base):
    """Core entity representing an uploaded environmental audio recording."""

    __tablename__ = "recordings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    extension: Mapped[str] = mapped_column(String(16), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=RecordingStatus.PENDING.value, index=True
    )

    original_storage_key: Mapped[str] = mapped_column(String(512), nullable=False)
    canonical_storage_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    peaks_storage_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    audio_metadata: Mapped["AudioMetadata | None"] = relationship(
        back_populates="recording",
        uselist=False,
        cascade="all, delete-orphan",
    )
    jobs: Mapped[list["ProcessingJob"]] = relationship(
        back_populates="recording",
        cascade="all, delete-orphan",
        order_by="desc(ProcessingJob.created_at)",
    )


class AudioMetadata(Base):
    """Technical metadata for both the original upload and canonical PCM WAV."""

    __tablename__ = "audio_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    recording_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("recordings.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )

    # Original audio properties
    format_name: Mapped[str] = mapped_column(String(128), nullable=False)
    codec_name: Mapped[str] = mapped_column(String(64), nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    sample_rate_hz: Mapped[int] = mapped_column(Integer, nullable=False)
    channels: Mapped[int] = mapped_column(Integer, nullable=False)
    channel_layout: Mapped[str | None] = mapped_column(String(64), nullable=True)
    bit_depth: Mapped[int | None] = mapped_column(Integer, nullable=True)
    bit_rate_bps: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sample_count: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Canonical working WAV properties
    canonical_codec: Mapped[str | None] = mapped_column(String(64), nullable=True)
    canonical_sample_rate_hz: Mapped[int | None] = mapped_column(Integer, nullable=True)
    canonical_channels: Mapped[int | None] = mapped_column(Integer, nullable=True)
    canonical_bit_depth: Mapped[int | None] = mapped_column(Integer, nullable=True)
    canonical_size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Amplitude summary from canonical waveform scan
    peak_dbfs: Mapped[float | None] = mapped_column(Float, nullable=True)
    rms_dbfs: Mapped[float | None] = mapped_column(Float, nullable=True)

    raw_probe_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    recording: Mapped[Recording] = relationship(back_populates="audio_metadata")


class ProcessingJob(Base):
    """Tracks ingestion and future processing pipeline jobs for a recording."""

    __tablename__ = "processing_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    recording_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("recordings.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    job_type: Mapped[str] = mapped_column(
        String(32), nullable=False, default=JobType.INGEST.value
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=JobStatus.QUEUED.value, index=True
    )
    stage: Mapped[str] = mapped_column(String(64), nullable=False, default="queued")
    progress_pct: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    recording: Mapped[Recording] = relationship(back_populates="jobs")
