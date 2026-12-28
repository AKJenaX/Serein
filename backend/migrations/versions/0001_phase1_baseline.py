"""Baseline schema matching Phase 1 SQLite models.

Revision ID: 0001_phase1_baseline
Revises:
Create Date: 2026-12-28
"""

import sqlalchemy as sa
from alembic import op

revision = "0001_phase1_baseline"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "recordings",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("extension", sa.String(length=16), nullable=False),
        sa.Column("mime_type", sa.String(length=128), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256_hash", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("original_storage_key", sa.String(length=512), nullable=False),
        sa.Column("canonical_storage_key", sa.String(length=512), nullable=True),
        sa.Column("peaks_storage_key", sa.String(length=512), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_recordings_sha256_hash", "recordings", ["sha256_hash"], unique=False)
    op.create_index("ix_recordings_status", "recordings", ["status"], unique=False)
    op.create_index("ix_recordings_created_at", "recordings", ["created_at"], unique=False)

    op.create_table(
        "audio_metadata",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("recording_id", sa.String(length=36), nullable=False),
        sa.Column("format_name", sa.String(length=128), nullable=False),
        sa.Column("codec_name", sa.String(length=64), nullable=False),
        sa.Column("duration_seconds", sa.Float(), nullable=False),
        sa.Column("sample_rate_hz", sa.Integer(), nullable=False),
        sa.Column("channels", sa.Integer(), nullable=False),
        sa.Column("channel_layout", sa.String(length=64), nullable=True),
        sa.Column("bit_depth", sa.Integer(), nullable=True),
        sa.Column("bit_rate_bps", sa.Integer(), nullable=True),
        sa.Column("sample_count", sa.Integer(), nullable=True),
        sa.Column("canonical_codec", sa.String(length=64), nullable=True),
        sa.Column("canonical_sample_rate_hz", sa.Integer(), nullable=True),
        sa.Column("canonical_channels", sa.Integer(), nullable=True),
        sa.Column("canonical_bit_depth", sa.Integer(), nullable=True),
        sa.Column("canonical_size_bytes", sa.Integer(), nullable=True),
        sa.Column("peak_dbfs", sa.Float(), nullable=True),
        sa.Column("rms_dbfs", sa.Float(), nullable=True),
        sa.Column("raw_probe_json", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["recording_id"], ["recordings.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("recording_id"),
    )
    op.create_index("ix_audio_metadata_recording_id", "audio_metadata", ["recording_id"], unique=True)

    op.create_table(
        "processing_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("recording_id", sa.String(length=36), nullable=False),
        sa.Column("job_type", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("stage", sa.String(length=64), nullable=False),
        sa.Column("progress_pct", sa.Integer(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["recording_id"], ["recordings.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_processing_jobs_recording_id", "processing_jobs", ["recording_id"], unique=False)
    op.create_index("ix_processing_jobs_status", "processing_jobs", ["status"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_processing_jobs_status", table_name="processing_jobs")
    op.drop_index("ix_processing_jobs_recording_id", table_name="processing_jobs")
    op.drop_table("processing_jobs")

    op.drop_index("ix_audio_metadata_recording_id", table_name="audio_metadata")
    op.drop_table("audio_metadata")

    op.drop_index("ix_recordings_created_at", table_name="recordings")
    op.drop_index("ix_recordings_status", table_name="recordings")
    op.drop_index("ix_recordings_sha256_hash", table_name="recordings")
    op.drop_table("recordings")
