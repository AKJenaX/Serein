import json
import logging
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.orm.exc import StaleDataError

from serein.audio.components.aggregator import AGGREGATOR_VERSION, aggregate_events_to_components
from serein.audio.components.characterizer import (
    CHARACTERIZER_VERSION,
    characterize_components_from_file,
)
from serein.audio.components.prioritizer import PRIORITIZER_VERSION, prioritize_component
from serein.core.exceptions import NotFoundError, ValidationError
from serein.db.models import (
    ComponentEnrichmentRecord,
    ProcessingJob,
    Recording,
    SoundEventDetectionRecord,
)
from serein.domain.analysis import SoundEvent
from serein.domain.components import (
    COMPONENT_SCIENTIFIC_DISCLAIMER,
    AcousticComponent,
    ComponentAggregationConfig,
    ComponentListResponse,
    ComponentProvenance,
    PrioritizationWeights,
)
from serein.domain.models import JobStatus, JobType
from serein.domain.taxonomy import TAXONOMY_VERSION, VALID_CATEGORIES
from serein.jobs.runner import JobCancelledError
from serein.repositories.components import ComponentRepository
from serein.storage.base import StorageBackend

logger = logging.getLogger(__name__)


class ComponentService:
    """Fault-isolated Phase 2C acoustic component enrichment and retrieval service."""

    def __init__(
        self,
        *,
        session: Session | None = None,
        session_factory: sessionmaker[Session],
        storage: StorageBackend,
        aggregation_config: ComponentAggregationConfig | None = None,
        prioritization_weights: PrioritizationWeights | None = None,
    ) -> None:
        self._session = session
        self._session_factory = session_factory
        self._storage = storage
        self._agg_config = aggregation_config or ComponentAggregationConfig()
        self._weights = prioritization_weights or PrioritizationWeights()

    def _safe_delete_artifact(self, key: str, *, excluding_detection_id: str | None = None) -> None:
        try:
            with self._session_factory() as check_db:
                stmt = (
                    select(func.count())
                    .select_from(ComponentEnrichmentRecord)
                    .where(ComponentEnrichmentRecord.artifact_storage_key == key)
                )
                if excluding_detection_id is not None:
                    stmt = stmt.where(
                        ComponentEnrichmentRecord.detection_id != excluding_detection_id
                    )
                if (check_db.scalar(stmt) or 0) > 0:
                    return
            self._storage.delete(key)
        except Exception as exc:
            logger.warning("Failed to delete stale component artifact %s: %s", key, exc)

    def build_components(
        self,
        *,
        recording_id: str,
        job_id: str | None,
        detection_model_id: str,
        detection_model_version: str,
        events: list[SoundEvent],
        canonical_path: Path,
        recording_duration_s: float,
    ) -> list[AcousticComponent]:
        """Pure pipeline: aggregate -> characterize active windows -> prioritize."""
        candidates = aggregate_events_to_components(
            events,
            recording_duration_s=recording_duration_s,
            config=self._agg_config,
        )
        if not candidates:
            return []

        chars_by_id = characterize_components_from_file(canonical_path, candidates)
        components: list[AcousticComponent] = []
        for cand in candidates:
            chars = chars_by_id[cand.component_id]
            prio = prioritize_component(cand, chars, self._weights)
            provenance = ComponentProvenance(
                model_id=detection_model_id,
                model_version=detection_model_version,
                taxonomy_version=TAXONOMY_VERSION,
                taxonomy_provenance=cand.taxonomy_provenance,
                aggregator_version=AGGREGATOR_VERSION,
                characterizer_version=CHARACTERIZER_VERSION,
                prioritizer_version=PRIORITIZER_VERSION,
            )
            components.append(
                AcousticComponent(
                    component_id=cand.component_id,
                    recording_id=recording_id,
                    job_id=job_id,
                    category=cand.category,
                    label=cand.label,
                    class_index=cand.class_index,
                    source_labels=cand.source_labels,
                    confidence=cand.confidence,
                    occurrences=cand.occurrences,
                    recording_duration_s=cand.recording_duration_s,
                    temporal_profile=cand.temporal_profile,
                    acoustic_characteristics=chars,
                    prioritization=prio,
                    provenance=provenance,
                )
            )
        components.sort(
            key=lambda c: (-c.prioritization.priority_score, c.first_onset_s, c.component_id)
        )
        return components

    def enrich_detection(
        self,
        *,
        recording_id: str,
        detection_id: str,
        job_id: str | None,
        canonical_key: str,
        recording_duration_s: float,
        detection_model_id: str,
        detection_model_version: str,
        events: list[SoundEvent],
    ) -> str:
        """Execute fault-isolated component enrichment for a committed detection run.

        Never raises non-cancellation failures into Phase 2B detection so completed
        base event detection cannot be corrupted by optional enrichment errors.
        """
        artifact_key = f"recordings/{recording_id}/analysis/components.json"
        wrote_artifact = False

        # Step 1: Mark running in its own transaction
        with self._session_factory() as db:
            if db.get(Recording, recording_id) is None or db.get(SoundEventDetectionRecord, detection_id) is None:
                raise JobCancelledError(f"Detection {detection_id} removed before component enrichment.")
            repo = ComponentRepository(db)
            repo.upsert_enrichment_state(
                recording_id=recording_id,
                detection_id=detection_id,
                job_id=job_id,
                status="running",
            )
            try:
                db.commit()
            except (IntegrityError, StaleDataError) as exc:
                db.rollback()
                raise JobCancelledError("Detection deleted concurrently at enrichment start.") from exc

        try:
            if not self._storage.exists(canonical_key):
                raise FileNotFoundError("Canonical audio file is unavailable for component characterization.")
            canonical_path = self._storage.resolve_path(canonical_key)
            components = self.build_components(
                recording_id=recording_id,
                job_id=job_id,
                detection_model_id=detection_model_id,
                detection_model_version=detection_model_version,
                events=events,
                canonical_path=canonical_path,
                recording_duration_s=recording_duration_s,
            )

            artifact_payload = {
                "recording_id": recording_id,
                "detection_id": detection_id,
                "job_id": job_id,
                "enrichment_status": "succeeded",
                "taxonomy_version": TAXONOMY_VERSION,
                "aggregator_version": AGGREGATOR_VERSION,
                "characterizer_version": CHARACTERIZER_VERSION,
                "prioritizer_version": PRIORITIZER_VERSION,
                "total_components": len(components),
                "disclaimer": COMPONENT_SCIENTIFIC_DISCLAIMER,
                "components": [c.model_dump(mode="json") for c in components],
            }

            with self._session_factory() as db:
                if db.get(Recording, recording_id) is None or db.get(SoundEventDetectionRecord, detection_id) is None:
                    raise JobCancelledError("Detection deleted before persisting components.")

                self._storage.save_bytes(
                    artifact_key,
                    json.dumps(artifact_payload, separators=(",", ":")).encode("utf-8"),
                )
                wrote_artifact = True

                repo = ComponentRepository(db)
                enrichment = repo.upsert_enrichment_state(
                    recording_id=recording_id,
                    detection_id=detection_id,
                    job_id=job_id,
                    status="succeeded",
                    artifact_storage_key=artifact_key,
                    warnings=[],
                    error_message=None,
                    component_count=len(components),
                )
                repo.replace_components(enrichment=enrichment, components=components)
                try:
                    db.commit()
                except (IntegrityError, StaleDataError) as exc:
                    db.rollback()
                    if wrote_artifact:
                        try:
                            self._storage.delete(artifact_key)
                        except Exception:
                            pass
                    raise JobCancelledError("Detection deleted concurrently during component commit.") from exc
            return "succeeded"
        except JobCancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Phase 2C component enrichment failed for detection %s (recording %s): %s",
                detection_id,
                recording_id,
                exc,
                exc_info=True,
            )
            # Remove either a newly written partial artifact or any stale components.json
            # left by an earlier succeeded run for this recording so disk matches SQLite.
            self._safe_delete_artifact(artifact_key, excluding_detection_id=detection_id)
            # Record explicit failure state without touching completed Phase 2B detection.
            with self._session_factory() as db:
                if db.get(SoundEventDetectionRecord, detection_id) is not None:
                    repo = ComponentRepository(db)
                    repo.upsert_enrichment_state(
                        recording_id=recording_id,
                        detection_id=detection_id,
                        job_id=job_id,
                        status="failed",
                        artifact_storage_key=None,
                        warnings=["Component enrichment failed; base Phase 2B event detection remains intact."],
                        error_message="Component enrichment failed due to an internal error.",
                    )
                    try:
                        db.commit()
                    except (IntegrityError, StaleDataError):
                        db.rollback()
            return "failed"

    def get_components_for_job(
        self,
        job_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
        category: str | None = None,
        min_confidence: float | None = None,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> ComponentListResponse:
        if self._session is None:
            raise RuntimeError("Active DB session is required for get_components_for_job.")

        if category is not None and category not in VALID_CATEGORIES:
            raise ValidationError(
                f"Invalid category '{category}'. Valid categories: {', '.join(VALID_CATEGORIES)}.",
                code="INVALID_CATEGORY",
                details={"valid_categories": list(VALID_CATEGORIES)},
            )
        if start_s is not None and end_s is not None and end_s <= start_s:
            raise ValidationError(
                "end_s must be strictly greater than start_s.",
                code="INVALID_TIME_RANGE",
            )

        job = self._session.get(ProcessingJob, job_id)
        if job is None:
            raise NotFoundError(
                f"Analysis job '{job_id}' was not found.",
                code="JOB_NOT_FOUND",
                details={"job_id": job_id},
            )
        if job.job_type != JobType.DETECT_EVENTS.value:
            raise ValidationError(
                f"Job '{job_id}' has type '{job.job_type}'; components are only available for 'detect_events' jobs.",
                code="INVALID_JOB_TYPE",
                details={"job_id": job_id, "job_type": job.job_type},
            )

        if job.status in (JobStatus.QUEUED.value, JobStatus.RUNNING.value):
            return ComponentListResponse(
                job_id=job_id,
                recording_id=job.recording_id,
                enrichment_status="pending",
                limit=limit,
                offset=offset,
                warnings=["Event detection job is still in progress; components are pending."],
            )

        repo = ComponentRepository(self._session)
        enrichment = repo.get_enrichment_by_job(job_id)
        if enrichment is None:
            det = self._session.scalars(
                select(SoundEventDetectionRecord).where(
                    SoundEventDetectionRecord.job_id == job_id
                )
            ).first()
            if det is None:
                raise NotFoundError(
                    f"No active event detection found for job '{job_id}'. "
                    "It may have failed or been superseded by a newer analysis run.",
                    code="DETECTION_NOT_FOUND",
                    details={"job_id": job_id, "job_status": job.status},
                )
            return ComponentListResponse(
                job_id=job_id,
                recording_id=det.recording_id,
                enrichment_status="unavailable",
                limit=limit,
                offset=offset,
                warnings=["Component enrichment has not run for this detection."],
            )

        if enrichment.status in ("pending", "running"):
            return ComponentListResponse(
                job_id=job_id,
                recording_id=enrichment.recording_id,
                enrichment_status=enrichment.status,  # type: ignore[arg-type]
                limit=limit,
                offset=offset,
                warnings=json.loads(enrichment.warnings_json),
                taxonomy_version=enrichment.taxonomy_version,
            )

        if enrichment.status in ("failed", "unavailable"):
            return ComponentListResponse(
                job_id=job_id,
                recording_id=enrichment.recording_id,
                enrichment_status=enrichment.status,  # type: ignore[arg-type]
                limit=limit,
                offset=offset,
                warnings=json.loads(enrichment.warnings_json),
                error_message=enrichment.error_message,
                taxonomy_version=enrichment.taxonomy_version,
                enriched_at=enrichment.updated_at,
            )

        components, total = repo.query_components(
            enrichment_id=enrichment.id,
            limit=limit,
            offset=offset,
            category=category,
            min_confidence=min_confidence,
            start_s=start_s,
            end_s=end_s,
        )
        return ComponentListResponse(
            job_id=job_id,
            recording_id=enrichment.recording_id,
            enrichment_status="succeeded",
            total_components=total,
            limit=limit,
            offset=offset,
            has_more=(offset + len(components)) < total,
            components=components,
            warnings=json.loads(enrichment.warnings_json),
            taxonomy_version=enrichment.taxonomy_version,
            enriched_at=enrichment.updated_at,
        )
