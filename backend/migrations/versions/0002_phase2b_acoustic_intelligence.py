"""Add Phase 2B acoustic analysis and sound event detection tables.

Revision ID: 0002_phase2b_acoustic_intelligence
Revises: 0001_phase1_baseline
Create Date: 2026-12-28
"""

import sqlalchemy as sa
from alembic import op

revision = "0002_phase2b_acoustic_intelligence"
down_revision = "0001_phase1_baseline"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "audio_analyses",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("recording_id", sa.String(length=36), nullable=False),
        sa.Column("job_id", sa.String(length=36), nullable=True),
        sa.Column("engine_name", sa.String(length=64), nullable=False),
        sa.Column("engine_version", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("profile_storage_key", sa.String(length=512), nullable=False),
        sa.Column("spectrogram_storage_key", sa.String(length=512), nullable=True),
        sa.Column("summary_json", sa.Text(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["processing_jobs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["recording_id"], ["recordings.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("recording_id"),
    )
    op.create_index("ix_audio_analyses_recording_id", "audio_analyses", ["recording_id"], unique=True)

    op.create_table(
        "event_detections",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("recording_id", sa.String(length=36), nullable=False),
        sa.Column("job_id", sa.String(length=36), nullable=True),
        sa.Column("model_id", sa.String(length=128), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("prediction_granularity", sa.String(length=16), nullable=False),
        sa.Column("taxonomy", sa.String(length=64), nullable=False),
        sa.Column("frame_count", sa.Integer(), nullable=False),
        sa.Column("config_json", sa.Text(), nullable=False),
        sa.Column("top_classes_json", sa.Text(), nullable=False),
        sa.Column("warnings_json", sa.Text(), nullable=False),
        sa.Column("metadata_json", sa.Text(), nullable=False),
        sa.Column("result_storage_key", sa.String(length=512), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["processing_jobs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["recording_id"], ["recordings.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("recording_id"),
    )
    op.create_index("ix_event_detections_recording_id", "event_detections", ["recording_id"], unique=True)

    op.create_table(
        "sound_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("detection_id", sa.String(length=36), nullable=False),
        sa.Column("recording_id", sa.String(length=36), nullable=False),
        sa.Column("event_id", sa.String(length=64), nullable=False),
        sa.Column("class_name", sa.String(length=128), nullable=False),
        sa.Column("class_index", sa.Integer(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("peak_score", sa.Float(), nullable=False),
        sa.Column("mean_score", sa.Float(), nullable=False),
        sa.Column("start_s", sa.Float(), nullable=False),
        sa.Column("end_s", sa.Float(), nullable=False),
        sa.Column("duration_seconds", sa.Float(), nullable=False),
        sa.Column("frame_count", sa.Integer(), nullable=False),
        sa.Column("first_frame_index", sa.Integer(), nullable=False),
        sa.Column("last_frame_index", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["detection_id"], ["event_detections.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["recording_id"], ["recordings.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_sound_events_detection_id", "sound_events", ["detection_id"], unique=False)
    op.create_index("ix_sound_events_recording_id", "sound_events", ["recording_id"], unique=False)
    op.create_index("ix_sound_events_class_name", "sound_events", ["class_name"], unique=False)
    op.create_index("ix_sound_events_start_s", "sound_events", ["start_s"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_sound_events_start_s", table_name="sound_events")
    op.drop_index("ix_sound_events_class_name", table_name="sound_events")
    op.drop_index("ix_sound_events_recording_id", table_name="sound_events")
    op.drop_index("ix_sound_events_detection_id", table_name="sound_events")
    op.drop_table("sound_events")

    op.drop_index("ix_event_detections_recording_id", table_name="event_detections")
    op.drop_table("event_detections")

    op.drop_index("ix_audio_analyses_recording_id", table_name="audio_analyses")
    op.drop_table("audio_analyses")
