from typing import Any, Literal

from pydantic import BaseModel, Field

CheckStatus = Literal["pass", "warn", "fail"]

SIGNAL_EVALUATION_DISCLAIMER = (
    "Deterministic signal-integrity checks verify mathematical safety, format preservation, "
    "and measurable acoustic energy deltas. They do NOT establish whether a semantic "
    "user instruction was perceptually satisfied."
)


class EvaluationCheck(BaseModel):
    name: str
    status: CheckStatus
    message: str
    measured: dict[str, Any] = Field(default_factory=dict)


class SignalMetrics(BaseModel):
    input_duration_seconds: float
    output_duration_seconds: float
    duration_delta_ms: float
    input_sample_rate_hz: int
    output_sample_rate_hz: int
    input_channels: int
    output_channels: int
    nan_count: int
    inf_count: int
    clipped_samples: int
    input_peak_dbfs: float | None = None
    output_peak_dbfs: float | None = None
    output_true_peak_dbfs: float | None = None
    input_rms_dbfs: float | None = None
    output_rms_dbfs: float | None = None
    output_crest_factor_db: float | None = None
    output_dc_offset: float
    input_lufs: float | None = None
    output_lufs: float | None = None
    lufs_delta: float | None = None
    reconstruction_max_abs_err: float | None = None
    reconstruction_energy_ratio: float | None = None
    residual_correlation: float | None = None
    residual_rms_delta_db: float | None = None


class OperationDelta(BaseModel):
    op_id: str
    label: str
    action: str
    input_rms_dbfs: float | None = None
    output_rms_dbfs: float | None = None
    rms_delta_db: float | None = None
    scope: str


class SemanticEvaluation(BaseModel):
    status: Literal["not_evaluated", "evaluated"] = "not_evaluated"
    details: dict[str, Any] = Field(default_factory=dict)


class SignalIntegrityReport(BaseModel):
    overall_status: CheckStatus
    execution_mode: str
    metrics: SignalMetrics
    checks: list[EvaluationCheck]
    operation_deltas: list[OperationDelta] = Field(default_factory=list)
    semantic_evaluation: SemanticEvaluation = Field(default_factory=SemanticEvaluation)
    disclaimer: str = SIGNAL_EVALUATION_DISCLAIMER
