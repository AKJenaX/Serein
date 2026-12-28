from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from serein.core.exceptions import PlanValidationError
from serein.domain.audio import FreqBand, TimeSpan

PLAN_SCHEMA_VERSION = "1.0"


class ActionType(StrEnum):
    PRESERVE = "preserve"
    SUPPRESS = "suppress"
    SOFTEN = "soften"
    ENHANCE = "enhance"
    REPLACE = "replace"
    TRANSFORM = "transform"


class ConflictPolicy(StrEnum):
    PRIORITY_DESC = "priority_desc"
    EXPLICIT_TARGET_WINS = "explicit_target_wins"
    PRESERVE_OVERRIDES = "preserve_overrides"
    REJECT_HARD_CONFLICT = "reject_hard_conflict"


class ExecutionMode(StrEnum):
    AUTO = "auto"
    STEM_SEPARATED = "stem_separated"
    DSP_FALLBACK = "dsp_fallback"


class PlannerSource(StrEnum):
    MANUAL = "manual"
    RULE_BASED = "rule_based"
    LLM_ASSISTED = "llm_assisted"


class ReductionMode(StrEnum):
    GAIN = "gain"
    BAND_ATTENUATION = "band_attenuation"
    TIME_REGION_ATTENUATION = "time_region_attenuation"
    SOFT_MASK = "soft_mask"


class EQBandType(StrEnum):
    BELL = "bell"
    LOW_SHELF = "low_shelf"
    HIGH_SHELF = "high_shelf"
    HIGH_PASS = "high_pass"
    LOW_PASS = "low_pass"
    BAND_STOP = "band_stop"


class EQBand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: EQBandType
    freq_hz: float = Field(gt=0.0)
    gain_db: float = Field(default=0.0, ge=-36.0, le=18.0)
    q: float = Field(default=1.0, ge=0.1, le=20.0)


class CompressionParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    threshold_dbfs: float = Field(ge=-60.0, le=0.0)
    ratio: float = Field(ge=1.0, le=20.0)
    attack_ms: float = Field(default=10.0, ge=0.1, le=500.0)
    release_ms: float = Field(default=100.0, ge=1.0, le=2000.0)


class OperationParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gain_db: float | None = Field(default=None, ge=-60.0, le=18.0)
    reduction_mode: ReductionMode | None = None
    eq_bands: list[EQBand] = Field(default_factory=list)
    high_pass_hz: float | None = Field(default=None, gt=0.0)
    low_pass_hz: float | None = Field(default=None, gt=0.0)
    compression: CompressionParams | None = None
    dynamic_threshold_dbfs: float | None = Field(default=None, ge=-60.0, le=0.0)
    attack_ms: float | None = Field(default=None, ge=0.1, le=500.0)
    release_ms: float | None = Field(default=None, ge=1.0, le=2000.0)
    fade_ms: float = Field(default=20.0, ge=0.0, le=1000.0)
    dry_wet: float = Field(default=1.0, ge=0.0, le=1.0)
    replacement_prompt: str | None = None

    @model_validator(mode="after")
    def _validate_filter_pair(self) -> "OperationParameters":
        if (
            self.high_pass_hz is not None
            and self.low_pass_hz is not None
            and self.high_pass_hz >= self.low_pass_hz
        ):
            raise ValueError("high_pass_hz must be strictly less than low_pass_hz.")
        return self


class TargetSelector(BaseModel):
    model_config = ConfigDict(extra="forbid")

    component_id: str | None = Field(default=None, min_length=1, max_length=128)
    label: str = Field(min_length=1, max_length=128)
    natural_description: str | None = Field(default=None, max_length=500)
    # None means the full recording; empty list [] is explicitly rejected.
    time_ranges: list[TimeSpan] | None = Field(default=None, min_length=1)
    freq_band_hz: FreqBand | None = None


class TransformOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op_id: str = Field(min_length=1, max_length=128)
    order: int = Field(ge=0)
    priority: int = Field(default=50, ge=0, le=1000)
    enabled: bool = True
    target: TargetSelector
    action: ActionType
    intensity: float = Field(default=1.0, ge=0.0, le=1.0)
    parameters: OperationParameters = Field(default_factory=OperationParameters)
    notes: str | None = Field(default=None, max_length=500)


class PreservationConstraints(BaseModel):
    """Global preservation constraints.

    Note: `preserve_residual` and `residual_gain_db` take effect once neural stem
    separation is enabled (Phase 3+). In Phase 2A `dsp_fallback` mode, changes
    outside targeted time ranges are preserved by the mask envelope, while
    `match_duration`, `preserve_channels`, `preserve_sample_rate`,
    `max_loudness_drift_lufs`, and `true_peak_ceiling_dbfs` guide DSP/evaluation.
    """

    model_config = ConfigDict(extra="forbid")

    preserve_residual: bool = True
    residual_gain_db: float = Field(default=0.0, ge=-60.0, le=12.0)
    match_duration: bool = True
    preserve_channels: bool = True
    preserve_sample_rate: bool = True
    max_loudness_drift_lufs: float = Field(default=2.0, gt=0.0, le=24.0)
    true_peak_ceiling_dbfs: float = Field(default=-1.0, ge=-12.0, le=-0.1)


class MasteringSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    normalize_lufs: float | None = Field(default=None, ge=-40.0, le=-6.0)
    enable_limiter: bool = True
    limiter_ceiling_dbfs: float = Field(default=-1.0, ge=-12.0, le=-0.1)
    output_format: Literal["wav"] = "wav"
    output_bit_depth: Literal[16] = 16


_EXCLUSIVE_ACTION_PAIRS: set[frozenset[ActionType]] = {
    frozenset({ActionType.PRESERVE, ActionType.SUPPRESS}),
    frozenset({ActionType.PRESERVE, ActionType.REPLACE}),
    frozenset({ActionType.PRESERVE, ActionType.TRANSFORM}),
    frozenset({ActionType.SUPPRESS, ActionType.ENHANCE}),
    frozenset({ActionType.SUPPRESS, ActionType.REPLACE}),
}


def _targets_match(a: TargetSelector, b: TargetSelector) -> bool:
    if a.component_id and b.component_id:
        return a.component_id == b.component_id
    return a.label.strip().lower() == b.label.strip().lower()


def _ranges_overlap(a: list[TimeSpan] | None, b: list[TimeSpan] | None) -> bool:
    # None explicitly means the entire recording (empty lists are rejected by schema).
    if a is None or b is None:
        return True
    return any(span_a.overlaps(span_b) for span_a in a for span_b in b)


def _specificity_key(target: TargetSelector) -> tuple[int, int, int]:
    """Deterministic specificity rank: component_id > time_ranges > freq_band_hz."""
    return (
        1 if target.component_id else 0,
        1 if target.time_ranges is not None else 0,
        1 if target.freq_band_hz is not None else 0,
    )


def _freq_bands_overlap(a: FreqBand | None, b: FreqBand | None) -> bool:
    if a is None or b is None:
        return False
    return a.low_hz < b.high_hz and b.low_hz < a.high_hz


class TransformationPlan(BaseModel):
    """Versioned declarative plan describing component-level acoustic transformations."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = PLAN_SCHEMA_VERSION
    plan_id: str = Field(min_length=1, max_length=128)
    recording_id: str = Field(min_length=1, max_length=128)
    source_variant: Literal["canonical"] = "canonical"
    user_instruction: str | None = Field(default=None, max_length=2000)
    planner_source: PlannerSource = PlannerSource.MANUAL
    execution_mode: ExecutionMode = ExecutionMode.AUTO
    conflict_policy: ConflictPolicy = ConflictPolicy.PRIORITY_DESC
    preservation: PreservationConstraints = Field(default_factory=PreservationConstraints)
    operations: list[TransformOperation] = Field(min_length=1)
    mastering: MasteringSettings = Field(default_factory=MasteringSettings)

    @model_validator(mode="after")
    def _validate_operations(self) -> "TransformationPlan":
        seen_ids: set[str] = set()
        for op in self.operations:
            if op.op_id in seen_ids:
                raise ValueError(f"Duplicate op_id '{op.op_id}' in transformation plan.")
            seen_ids.add(op.op_id)

        enabled = [op for op in self.operations if op.enabled]
        for i in range(len(enabled)):
            for j in range(i + 1, len(enabled)):
                op_a, op_b = enabled[i], enabled[j]
                if not _targets_match(op_a.target, op_b.target):
                    continue
                if not _ranges_overlap(op_a.target.time_ranges, op_b.target.time_ranges):
                    continue
                if frozenset({op_a.action, op_b.action}) not in _EXCLUSIVE_ACTION_PAIRS:
                    continue

                is_ambiguous = False
                if self.conflict_policy == ConflictPolicy.REJECT_HARD_CONFLICT:
                    is_ambiguous = True
                elif self.conflict_policy == ConflictPolicy.PRIORITY_DESC:
                    is_ambiguous = op_a.priority == op_b.priority
                elif self.conflict_policy == ConflictPolicy.EXPLICIT_TARGET_WINS:
                    is_ambiguous = (
                        _specificity_key(op_a.target) == _specificity_key(op_b.target)
                        and op_a.priority == op_b.priority
                    )
                # PRESERVE_OVERRIDES is always unambiguous because preserve wins.

                if is_ambiguous:
                    raise ValueError(
                        f"Conflicting actions '{op_a.action}' ({op_a.op_id}) and "
                        f"'{op_b.action}' ({op_b.op_id}) target the same component "
                        f"'{op_a.target.label}' over overlapping time ranges."
                    )

        return self

    def validate_against_audio(self, *, duration_seconds: float, sample_rate_hz: int) -> None:
        """Validate frequency bounds against Nyquist and time ranges against duration."""
        nyquist = sample_rate_hz / 2.0
        tolerance = 1e-3

        for op in self.operations:
            if not op.enabled:
                continue
            if op.target.time_ranges:
                for span in op.target.time_ranges:
                    if span.end_s > duration_seconds + tolerance:
                        raise PlanValidationError(
                            f"Operation '{op.op_id}' time range end ({span.end_s:.3f}s) "
                            f"exceeds recording duration ({duration_seconds:.3f}s).",
                            details={"op_id": op.op_id, "end_s": span.end_s, "duration_seconds": duration_seconds},
                        )
            if op.target.freq_band_hz and op.target.freq_band_hz.high_hz >= nyquist:
                raise PlanValidationError(
                    f"Operation '{op.op_id}' freq_band_hz.high_hz "
                    f"({op.target.freq_band_hz.high_hz} Hz) must be below Nyquist ({nyquist} Hz).",
                    details={"op_id": op.op_id, "nyquist_hz": nyquist},
                )
            if op.parameters.high_pass_hz and op.parameters.high_pass_hz >= nyquist:
                raise PlanValidationError(
                    f"Operation '{op.op_id}' high_pass_hz must be below Nyquist ({nyquist} Hz).",
                    details={"op_id": op.op_id, "nyquist_hz": nyquist},
                )
            if op.parameters.low_pass_hz and op.parameters.low_pass_hz >= nyquist:
                raise PlanValidationError(
                    f"Operation '{op.op_id}' low_pass_hz must be below Nyquist ({nyquist} Hz).",
                    details={"op_id": op.op_id, "nyquist_hz": nyquist},
                )
            for band in op.parameters.eq_bands:
                if band.freq_hz >= nyquist:
                    raise PlanValidationError(
                        f"Operation '{op.op_id}' EQ band frequency ({band.freq_hz} Hz) "
                        f"must be below Nyquist ({nyquist} Hz).",
                        details={"op_id": op.op_id, "freq_hz": band.freq_hz, "nyquist_hz": nyquist},
                    )

    def resolve_operations(self) -> tuple[list[TransformOperation], list[str]]:
        """Return enabled operations in execution order alongside conflict warnings.

        Tie-breaking rules by policy:
        - `PRESERVE_OVERRIDES`: `preserve` wins over exclusive actions regardless of priority.
        - `EXPLICIT_TARGET_WINS`: ranks `(has_component_id, has_time_ranges, has_freq_band_hz)`
          first, then `priority` descending; exact ties are rejected during validation.
        - `PRIORITY_DESC`: higher `priority` wins; equal priorities are rejected during validation.
        """
        enabled = [op for op in self.operations if op.enabled]
        warnings: list[str] = []
        suppressed_ids: set[str] = set()

        for i in range(len(enabled)):
            for j in range(i + 1, len(enabled)):
                op_a, op_b = enabled[i], enabled[j]
                if op_a.op_id in suppressed_ids or op_b.op_id in suppressed_ids:
                    continue

                if _targets_match(op_a.target, op_b.target) and _ranges_overlap(
                    op_a.target.time_ranges, op_b.target.time_ranges
                ):
                    if frozenset({op_a.action, op_b.action}) in _EXCLUSIVE_ACTION_PAIRS:
                        if self.conflict_policy == ConflictPolicy.PRESERVE_OVERRIDES:
                            winner, loser = (
                                (op_a, op_b) if op_a.action == ActionType.PRESERVE else (op_b, op_a)
                            )
                        elif self.conflict_policy == ConflictPolicy.EXPLICIT_TARGET_WINS:
                            rank_a = (_specificity_key(op_a.target), op_a.priority)
                            rank_b = (_specificity_key(op_b.target), op_b.priority)
                            winner, loser = (op_a, op_b) if rank_a >= rank_b else (op_b, op_a)
                        else:
                            winner, loser = (
                                (op_a, op_b) if op_a.priority >= op_b.priority else (op_b, op_a)
                            )
                        suppressed_ids.add(loser.op_id)
                        warnings.append(
                            f"Resolved conflict on '{winner.target.label}': kept '{winner.op_id}' "
                            f"({winner.action}) and skipped '{loser.op_id}' ({loser.action})."
                        )
                        continue

                if (
                    _ranges_overlap(op_a.target.time_ranges, op_b.target.time_ranges)
                    and _freq_bands_overlap(op_a.target.freq_band_hz, op_b.target.freq_band_hz)
                    and ActionType.PRESERVE in (op_a.action, op_b.action)
                ):
                    warnings.append(
                        f"Soft spectral overlap between '{op_a.op_id}' ({op_a.action}, "
                        f"{op_a.target.label}) and '{op_b.op_id}' ({op_b.action}, "
                        f"{op_b.target.label}); in dsp_fallback mode attenuation may affect overlapping frequencies."
                    )

        resolved = [op for op in enabled if op.op_id not in suppressed_ids]
        resolved.sort(key=lambda op: (op.order, -op.priority, op.op_id))
        return resolved, warnings
