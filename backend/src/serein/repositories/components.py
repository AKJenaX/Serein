import json
import uuid

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from serein.audio.components.aggregator import AGGREGATOR_VERSION
from serein.audio.components.characterizer import CHARACTERIZER_VERSION
from serein.audio.components.prioritizer import PRIORITIZER_VERSION
from serein.db.models import AcousticComponentRecord, ComponentEnrichmentRecord, utc_now
from serein.domain.components import AcousticComponent, EnrichmentStatus
from serein.domain.taxonomy import TAXONOMY_VERSION


class ComponentRepository:
    """SQLAlchemy repository for Phase 2C component enrichment records and filtered pagination."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def get_enrichment_by_detection(self, detection_id: str) -> ComponentEnrichmentRecord | None:
        return self._session.scalars(
            select(ComponentEnrichmentRecord).where(
                ComponentEnrichmentRecord.detection_id == detection_id
            )
        ).first()

    def get_enrichment_by_job(self, job_id: str) -> ComponentEnrichmentRecord | None:
        return self._session.scalars(
            select(ComponentEnrichmentRecord).where(ComponentEnrichmentRecord.job_id == job_id)
        ).first()

    def upsert_enrichment_state(
        self,
        *,
        recording_id: str,
        detection_id: str,
        job_id: str | None,
        status: EnrichmentStatus,
        artifact_storage_key: str | None = None,
        warnings: list[str] | None = None,
        error_message: str | None = None,
        component_count: int | None = None,
    ) -> ComponentEnrichmentRecord:
        record = self.get_enrichment_by_detection(detection_id)
        now = utc_now()
        if record is None:
            record = ComponentEnrichmentRecord(
                id=str(uuid.uuid4()),
                recording_id=recording_id,
                detection_id=detection_id,
                job_id=job_id,
                status=status,
                taxonomy_version=TAXONOMY_VERSION,
                aggregator_version=AGGREGATOR_VERSION,
                characterizer_version=CHARACTERIZER_VERSION,
                prioritizer_version=PRIORITIZER_VERSION,
                component_count=component_count or 0,
                artifact_storage_key=artifact_storage_key,
                warnings_json=json.dumps(warnings or []),
                error_message=error_message[:2000] if error_message else None,
                created_at=now,
                updated_at=now,
            )
            self._session.add(record)
        else:
            record.job_id = job_id
            record.status = status
            record.taxonomy_version = TAXONOMY_VERSION
            record.aggregator_version = AGGREGATOR_VERSION
            record.characterizer_version = CHARACTERIZER_VERSION
            record.prioritizer_version = PRIORITIZER_VERSION
            if component_count is not None:
                record.component_count = component_count
            if artifact_storage_key is not None or status in ("failed", "unavailable"):
                record.artifact_storage_key = artifact_storage_key
            if warnings is not None:
                record.warnings_json = json.dumps(warnings)
            record.error_message = error_message[:2000] if error_message else None
            record.updated_at = now
        self._session.flush()
        return record

    def replace_components(
        self,
        *,
        enrichment: ComponentEnrichmentRecord,
        components: list[AcousticComponent],
    ) -> None:
        # Atomic idempotent replacement inside caller's transaction.
        self._session.execute(
            delete(AcousticComponentRecord).where(
                AcousticComponentRecord.enrichment_id == enrichment.id
            )
        )
        for comp in components:
            self._session.add(
                AcousticComponentRecord(
                    enrichment_id=enrichment.id,
                    detection_id=enrichment.detection_id,
                    recording_id=comp.recording_id,
                    job_id=comp.job_id,
                    component_id=comp.component_id,
                    category=comp.category,
                    label=comp.label,
                    class_index=comp.class_index,
                    aggregated_confidence=comp.confidence.aggregated_score,
                    peak_score=comp.confidence.peak_score,
                    mean_score=comp.confidence.mean_score,
                    detection_count=comp.confidence.detection_count,
                    occurrence_count=comp.occurrence_count,
                    first_onset_s=comp.first_onset_s,
                    last_offset_s=comp.last_offset_s,
                    active_duration_s=comp.active_duration_s,
                    relative_activity=comp.relative_activity,
                    temporal_profile=comp.temporal_profile,
                    priority_score=comp.prioritization.priority_score,
                    payload_json=json.dumps(comp.model_dump(mode="json"), separators=(",", ":")),
                )
            )
        enrichment.component_count = len(components)
        self._session.flush()

    def query_components(
        self,
        *,
        enrichment_id: str,
        limit: int = 50,
        offset: int = 0,
        category: str | None = None,
        min_confidence: float | None = None,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> tuple[list[AcousticComponent], int]:
        filters = [AcousticComponentRecord.enrichment_id == enrichment_id]
        if category is not None:
            filters.append(AcousticComponentRecord.category == category)
        if min_confidence is not None:
            filters.append(AcousticComponentRecord.aggregated_confidence >= min_confidence)
        # Temporal overlap filter against component span [first_onset_s, last_offset_s]
        if start_s is not None:
            filters.append(AcousticComponentRecord.last_offset_s > start_s)
        if end_s is not None:
            filters.append(AcousticComponentRecord.first_onset_s < end_s)

        total = int(
            self._session.scalar(
                select(func.count()).select_from(AcousticComponentRecord).where(*filters)
            )
            or 0
        )
        rows = list(
            self._session.scalars(
                select(AcousticComponentRecord)
                .where(*filters)
                .order_by(
                    AcousticComponentRecord.priority_score.desc(),
                    AcousticComponentRecord.first_onset_s.asc(),
                    AcousticComponentRecord.component_id.asc(),
                )
                .limit(limit)
                .offset(offset)
            ).all()
        )
        return [AcousticComponent.model_validate_json(r.payload_json) for r in rows], total
