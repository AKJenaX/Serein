"""Add Phase 2C acoustic component enrichment tables.

Revision ID: 0003_phase2c_acoustic_components
Revises: 0002_phase2b_acoustic_intelligence
Create Date: 2026-12-29
"""

import sqlalchemy as sa
from alembic import op

revision = "0003_phase2c_acoustic_components"
down_revision = "0002_phase2b_acoustic_intelligence"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "component_enrichments",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("recording_id", sa.String(length=36), nullable=False),
        sa.Column("detection_id", sa.String(length=36), nullable=False),
        sa.Column("job_id", sa.String(length=36), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("taxonomy_version", sa.String(length=32), nullable=False),
        sa.Column("aggregator_version", sa.String(length=32), nullable=False),
        sa.Column("characterizer_version", sa.String(length=32), nullable=False),
        sa.Column("prioritizer_version", sa.String(length=32), nullable=False),
        sa.Column("component_count", sa.Integer(), nullable=False),
        sa.Column("artifact_storage_key", sa.String(length=512), nullable=True),
        sa.Column("warnings_json", sa.Text(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["detection_id"], ["event_detections.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["job_id"], ["processing_jobs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["recording_id"], ["recordings.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("detection_id"),
    )
    op.create_index("ix_component_enrichments_recording_id", "component_enrichments", ["recording_id"], unique=False)
    op.create_index("ix_component_enrichments_detection_id", "component_enrichments", ["detection_id"], unique=True)
    op.create_index("ix_component_enrichments_job_id", "component_enrichments", ["job_id"], unique=False)

    op.create_table(
        "acoustic_components",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("enrichment_id", sa.String(length=36), nullable=False),
        sa.Column("detection_id", sa.String(length=36), nullable=False),
        sa.Column("recording_id", sa.String(length=36), nullable=False),
        sa.Column("job_id", sa.String(length=36), nullable=True),
        sa.Column("component_id", sa.String(length=64), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("label", sa.String(length=128), nullable=False),
        sa.Column("class_index", sa.Integer(), nullable=False),
        sa.Column("aggregated_confidence", sa.Float(), nullable=False),
        sa.Column("peak_score", sa.Float(), nullable=False),
        sa.Column("mean_score", sa.Float(), nullable=False),
        sa.Column("detection_count", sa.Integer(), nullable=False),
        sa.Column("occurrence_count", sa.Integer(), nullable=False),
        sa.Column("first_onset_s", sa.Float(), nullable=False),
        sa.Column("last_offset_s", sa.Float(), nullable=False),
        sa.Column("active_duration_s", sa.Float(), nullable=False),
        sa.Column("relative_activity", sa.Float(), nullable=False),
        sa.Column("temporal_profile", sa.String(length=32), nullable=False),
        sa.Column("priority_score", sa.Float(), nullable=False),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["detection_id"], ["event_detections.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["enrichment_id"], ["component_enrichments.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["job_id"], ["processing_jobs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["recording_id"], ["recordings.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("enrichment_id", "component_id", name="uq_acoustic_components_enrichment_comp"),
    )
    op.create_index("ix_acoustic_components_enrichment_id", "acoustic_components", ["enrichment_id"], unique=False)
    op.create_index("ix_acoustic_components_detection_id", "acoustic_components", ["detection_id"], unique=False)
    op.create_index("ix_acoustic_components_recording_id", "acoustic_components", ["recording_id"], unique=False)
    op.create_index("ix_acoustic_components_job_id", "acoustic_components", ["job_id"], unique=False)
    op.create_index("ix_acoustic_components_category", "acoustic_components", ["category"], unique=False)
    op.create_index("ix_acoustic_components_first_onset_s", "acoustic_components", ["first_onset_s"], unique=False)
    op.create_index("ix_acoustic_components_priority_score", "acoustic_components", ["priority_score"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_acoustic_components_priority_score", table_name="acoustic_components")
    op.drop_index("ix_acoustic_components_first_onset_s", table_name="acoustic_components")
    op.drop_index("ix_acoustic_components_category", table_name="acoustic_components")
    op.drop_index("ix_acoustic_components_job_id", table_name="acoustic_components")
    op.drop_index("ix_acoustic_components_recording_id", table_name="acoustic_components")
    op.drop_index("ix_acoustic_components_detection_id", table_name="acoustic_components")
    op.drop_index("ix_acoustic_components_enrichment_id", table_name="acoustic_components")
    op.drop_table("acoustic_components")

    op.drop_index("ix_component_enrichments_job_id", table_name="component_enrichments")
    op.drop_index("ix_component_enrichments_detection_id", table_name="component_enrichments")
    op.drop_index("ix_component_enrichments_recording_id", table_name="component_enrichments")
    op.drop_table("component_enrichments")
