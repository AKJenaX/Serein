"""Strongly validated acoustic component intelligence domain contracts.

Scientific distinction maintained throughout:
1. SoundEvent        -> single model-derived temporal detection segment.
2. AcousticComponent -> aggregation of related detections sharing model class identity.
3. SeparatedSource   -> future independently estimated audio waveform (NOT in Phase 2C).
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from serein.domain.taxonomy import TAXONOMY_VERSION, TaxonomyCategory

COMPONENT_SCIENTIFIC_DISCLAIMER = (
    "Acoustic components aggregate uncalibrated model detections over time. "
    "Component acoustic measurements are computed from time windows of the MIXED "
    "recording (time_window_mixture) and do NOT represent isolated source waveforms "
    "or source-separation confidence."
)

MeasurementScope = Literal[
    "recording_level",
    "time_window_mixture",
    "model_derived",
    "source_isolated",
]
TemporalProfile = Literal["continuous", "intermittent", "transient"]
EnrichmentStatus = Literal["pending", "running", "succeeded", "failed", "unavailable"]


_OCCURRENCE_COMPUTED_KEYS = frozenset({"duration_s"})
_COMPONENT_COMPUTED_KEYS = frozenset(
    {
        "occurrence_count",
        "first_onset_s",
        "last_offset_s",
        "span_duration_s",
        "active_duration_s",
        "relative_activity",
    }
)


class ComponentOccurrence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    source_event_ids: list[str] = Field(min_length=1)
    first_frame_index: int | None = Field(default=None, ge=0)
    last_frame_index: int | None = Field(default=None, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _strip_computed_on_load(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {k: v for k, v in value.items() if k not in _OCCURRENCE_COMPUTED_KEYS}
        return value

    @computed_field  # type: ignore[prop-decorator]
    @property
    def duration_s(self) -> float:
        return round(self.end_s - self.start_s, 3)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "ComponentOccurrence":
        if self.end_s <= self.start_s:
            raise ValueError("Occurrence end_s must be strictly greater than start_s.")
        if (
            self.first_frame_index is not None
            and self.last_frame_index is not None
            and self.last_frame_index < self.first_frame_index
        ):
            raise ValueError("last_frame_index must be >= first_frame_index.")
        if any(not eid.strip() for eid in self.source_event_ids):
            raise ValueError("source_event_ids must not contain empty values.")
        return self


class ComponentConfidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    peak_score: float = Field(ge=0.0, le=1.0)
    mean_score: float = Field(ge=0.0, le=1.0)
    aggregated_score: float = Field(ge=0.0, le=1.0)
    detection_count: int = Field(ge=1)
    aggregation_method: str = "duration_weighted_mean_with_peak"
    is_calibrated_probability: Literal[False] = False


class AcousticCharacteristics(BaseModel):
    """Time-window acoustic measurements of the mixed recording over active occurrences."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    measurement_scope: MeasurementScope = "time_window_mixture"
    recording_rms_dbfs: float | None = None
    recording_scope: Literal["recording_level"] = "recording_level"
    window_rms_linear: float | None = Field(default=None, ge=0.0)
    window_rms_dbfs: float | None = None
    relative_energy_db: float | None = None
    spectral_centroid_hz: float | None = Field(default=None, ge=0.0)
    spectral_bandwidth_hz: float | None = Field(default=None, ge=0.0)
    spectral_flatness: float | None = Field(default=None, ge=0.0, le=1.0)
    spectral_rolloff_hz: float | None = Field(default=None, ge=0.0)
    zero_crossing_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    temporal_rms_variability_db: float | None = Field(default=None, ge=0.0)
    temporal_centroid_variability_hz: float | None = Field(default=None, ge=0.0)
    frequency_distribution: dict[str, float] = Field(default_factory=dict)
    channel_policy: str = "mono_native"
    analyzed_frame_count: int = Field(default=0, ge=0)
    note: str = (
        "Measured across unioned active occurrence intervals of the mixed waveform; "
        "overlapping sources contribute to these values."
    )

    @model_validator(mode="after")
    def _reject_source_isolated_claim(self) -> "AcousticCharacteristics":
        if self.measurement_scope == "source_isolated":
            raise ValueError(
                "Phase 2C does not perform source separation; source_isolated measurements are disallowed."
            )
        return self


class PrioritizationWeights(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    model_confidence: float = Field(default=0.25, ge=0.0)
    relative_activity: float = Field(default=0.20, ge=0.0)
    temporal_persistence: float = Field(default=0.20, ge=0.0)
    continuity: float = Field(default=0.15, ge=0.0)
    repetition: float = Field(default=0.10, ge=0.0)
    spectral_concentration: float = Field(default=0.10, ge=0.0)

    @model_validator(mode="after")
    def _require_positive_sum(self) -> "PrioritizationWeights":
        total = (
            self.model_confidence
            + self.relative_activity
            + self.temporal_persistence
            + self.continuity
            + self.repetition
            + self.spectral_concentration
        )
        if total <= 0.0:
            raise ValueError("PrioritizationWeights must have a strictly positive sum.")
        return self

    def normalized(self) -> dict[str, float]:
        raw = {
            "model_confidence": self.model_confidence,
            "relative_activity": self.relative_activity,
            "temporal_persistence": self.temporal_persistence,
            "continuity": self.continuity,
            "repetition": self.repetition,
            "spectral_concentration": self.spectral_concentration,
        }
        total = sum(raw.values())
        return {k: round(v / total, 6) for k, v in raw.items()}


class ComponentPrioritization(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    priority_score: float = Field(ge=0.0, le=1.0)
    factor_scores: dict[str, float]
    factor_weights: dict[str, float]
    factor_contributions: dict[str, float]
    reasons: list[str]
    prioritization_version: str = "1.0.0"
    interpretation: str = (
        "Analytical attention score only; does not represent annoyance, harm, or undesirability."
    )


class ComponentProvenance(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    model_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    taxonomy_version: str = TAXONOMY_VERSION
    taxonomy_provenance: Literal["explicit_audioset_521", "unknown_fallback"] = "explicit_audioset_521"
    aggregator_version: str = "1.0.0"
    characterizer_version: str = "1.0.0"
    prioritizer_version: str = "1.0.0"
    separation_available: Literal[False] = False
    confidence_scope: Literal["model_derived"] = "model_derived"


class ComponentAggregationConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    min_confidence: float = Field(default=0.15, ge=0.0, le=1.0)
    merge_gap_s: float = Field(default=0.5, ge=0.0, le=10.0)
    min_occurrence_duration_s: float = Field(default=0.05, ge=0.01, le=30.0)
    continuous_activity_ratio: float = Field(default=0.70, gt=0.0, le=1.0)
    continuous_span_ratio: float = Field(default=0.60, gt=0.0, le=1.0)
    transient_max_duration_s: float = Field(default=1.5, gt=0.0, le=30.0)
    intermittent_min_occurrences: int = Field(default=2, ge=2, le=100)


class AcousticComponent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    component_id: str = Field(min_length=1, max_length=64)

    @model_validator(mode="before")
    @classmethod
    def _strip_computed_on_load(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {k: v for k, v in value.items() if k not in _COMPONENT_COMPUTED_KEYS}
        return value
    recording_id: str = Field(min_length=1)
    job_id: str | None = None
    category: TaxonomyCategory
    label: str = Field(min_length=1)
    class_index: int = Field(ge=-1)
    source_labels: list[str] = Field(min_length=1)
    confidence: ComponentConfidence
    occurrences: list[ComponentOccurrence] = Field(min_length=1)
    recording_duration_s: float = Field(gt=0.0)
    temporal_profile: TemporalProfile
    acoustic_characteristics: AcousticCharacteristics
    prioritization: ComponentPrioritization
    provenance: ComponentProvenance

    @computed_field  # type: ignore[prop-decorator]
    @property
    def occurrence_count(self) -> int:
        return len(self.occurrences)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def first_onset_s(self) -> float:
        return round(min(o.start_s for o in self.occurrences), 3)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def last_offset_s(self) -> float:
        return round(max(o.end_s for o in self.occurrences), 3)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def span_duration_s(self) -> float:
        return round(self.last_offset_s - self.first_onset_s, 3)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def active_duration_s(self) -> float:
        # Union interval duration so overlapping consolidated intervals never double count.
        intervals = sorted((o.start_s, o.end_s) for o in self.occurrences)
        merged_total = 0.0
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged_total += cur_e - cur_s
                cur_s, cur_e = s, e
        merged_total += cur_e - cur_s
        return round(merged_total, 3)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def relative_activity(self) -> float:
        return round(min(1.0, max(0.0, self.active_duration_s / self.recording_duration_s)), 4)

    @model_validator(mode="after")
    def _validate_recording_bounds(self) -> "AcousticComponent":
        tol = 0.005
        for occ in self.occurrences:
            if occ.end_s > self.recording_duration_s + tol:
                raise ValueError(
                    f"Occurrence end_s ({occ.end_s}) exceeds recording_duration_s ({self.recording_duration_s})."
                )
        return self


class ComponentListResponse(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    job_id: str
    recording_id: str | None = None
    enrichment_status: EnrichmentStatus
    total_components: int = 0
    limit: int = 50
    offset: int = 0
    has_more: bool = False
    components: list[AcousticComponent] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    taxonomy_version: str = TAXONOMY_VERSION
    enriched_at: datetime | None = None
    disclaimer: str = COMPONENT_SCIENTIFIC_DISCLAIMER
