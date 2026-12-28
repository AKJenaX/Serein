import pytest
from pydantic import ValidationError as PydanticValidationError

from serein.core.exceptions import PlanValidationError
from serein.domain.audio import FreqBand, TimeSpan
from serein.domain.plan import (
    ActionType,
    ConflictPolicy,
    EQBand,
    EQBandType,
    OperationParameters,
    TargetSelector,
    TransformationPlan,
    TransformOperation,
)


def _bengaluru_plan() -> TransformationPlan:
    return TransformationPlan.model_validate(
        {
            "schema_version": "1.0",
            "plan_id": "plan-blr-1",
            "recording_id": "rec-blr-1",
            "user_instruction": "Keep distant traffic, reduce horns by 70%, and soften nearby engines.",
            "conflict_policy": "priority_desc",
            "operations": [
                {
                    "op_id": "op_keep_traffic",
                    "order": 1,
                    "priority": 90,
                    "target": {
                        "component_id": "evt_001",
                        "label": "traffic_ambience",
                        "freq_band_hz": {"low_hz": 120.0, "high_hz": 2200.0},
                    },
                    "action": "preserve",
                    "intensity": 1.0,
                },
                {
                    "op_id": "op_reduce_horns",
                    "order": 2,
                    "priority": 100,
                    "target": {
                        "component_id": "evt_004",
                        "label": "vehicle_horn",
                        "time_ranges": [
                            {"start_s": 1.0, "end_s": 1.8},
                            {"start_s": 2.5, "end_s": 3.2},
                        ],
                        "freq_band_hz": {"low_hz": 450.0, "high_hz": 3800.0},
                    },
                    "action": "suppress",
                    "intensity": 0.7,
                    "parameters": {"fade_ms": 20.0},
                },
                {
                    "op_id": "op_soften_engines",
                    "order": 3,
                    "priority": 80,
                    "target": {
                        "component_id": "evt_002",
                        "label": "engine",
                        "freq_band_hz": {"low_hz": 60.0, "high_hz": 420.0},
                    },
                    "action": "soften",
                    "intensity": 0.5,
                    "parameters": {
                        "eq_bands": [{"type": "bell", "freq_hz": 140.0, "gain_db": -4.0, "q": 1.2}]
                    },
                },
            ],
        }
    )


def test_bengaluru_plan_validates_and_emits_soft_overlap_warnings() -> None:
    plan = _bengaluru_plan()
    plan.validate_against_audio(duration_seconds=5.0, sample_rate_hz=44100)
    ops, warnings = plan.resolve_operations()
    assert [op.op_id for op in ops] == ["op_keep_traffic", "op_reduce_horns", "op_soften_engines"]
    assert any("Soft spectral overlap" in w for w in warnings)


def test_plan_rejects_duplicates_invalid_bounds_and_nyquist_violations() -> None:
    with pytest.raises(PydanticValidationError):
        TransformationPlan(
            plan_id="dup",
            recording_id="rec",
            operations=[
                TransformOperation(
                    op_id="same",
                    order=1,
                    target=TargetSelector(label="horn"),
                    action=ActionType.SUPPRESS,
                ),
                TransformOperation(
                    op_id="same",
                    order=2,
                    target=TargetSelector(label="engine"),
                    action=ActionType.SOFTEN,
                ),
            ],
        )

    plan = TransformationPlan(
        plan_id="nyq",
        recording_id="rec",
        operations=[
            TransformOperation(
                op_id="op1",
                order=1,
                target=TargetSelector(
                    label="horn",
                    freq_band_hz=FreqBand(low_hz=1000.0, high_hz=25000.0),
                ),
                action=ActionType.SUPPRESS,
            )
        ],
    )
    with pytest.raises(PlanValidationError):
        plan.validate_against_audio(duration_seconds=5.0, sample_rate_hz=44100)

    span_plan = TransformationPlan(
        plan_id="dur",
        recording_id="rec",
        operations=[
            TransformOperation(
                op_id="op1",
                order=1,
                target=TargetSelector(
                    label="horn",
                    time_ranges=[TimeSpan(start_s=1.0, end_s=6.0)],
                ),
                action=ActionType.SUPPRESS,
            )
        ],
    )
    with pytest.raises(PlanValidationError):
        span_plan.validate_against_audio(duration_seconds=5.0, sample_rate_hz=44100)

    with pytest.raises(PydanticValidationError):
        OperationParameters(high_pass_hz=2000.0, low_pass_hz=500.0)

    eq_plan = TransformationPlan(
        plan_id="eq",
        recording_id="rec",
        operations=[
            TransformOperation(
                op_id="op1",
                order=1,
                target=TargetSelector(label="buzz"),
                action=ActionType.SOFTEN,
                parameters=OperationParameters(
                    eq_bands=[EQBand(type=EQBandType.BELL, freq_hz=22050.0, gain_db=-3.0)]
                ),
            )
        ],
    )
    with pytest.raises(PlanValidationError):
        eq_plan.validate_against_audio(duration_seconds=5.0, sample_rate_hz=44100)


def test_plan_conflict_detection_and_resolution() -> None:
    # Equal priority exclusive conflict is rejected
    with pytest.raises(PydanticValidationError):
        TransformationPlan(
            plan_id="c1",
            recording_id="rec",
            conflict_policy=ConflictPolicy.PRIORITY_DESC,
            operations=[
                TransformOperation(
                    op_id="a",
                    order=1,
                    priority=50,
                    target=TargetSelector(component_id="evt_1", label="horn"),
                    action=ActionType.PRESERVE,
                ),
                TransformOperation(
                    op_id="b",
                    order=2,
                    priority=50,
                    target=TargetSelector(component_id="evt_1", label="horn"),
                    action=ActionType.SUPPRESS,
                ),
            ],
        )

    # REJECT_HARD_CONFLICT rejects even when priorities differ
    with pytest.raises(PydanticValidationError):
        TransformationPlan(
            plan_id="c2",
            recording_id="rec",
            conflict_policy=ConflictPolicy.REJECT_HARD_CONFLICT,
            operations=[
                TransformOperation(
                    op_id="a",
                    order=1,
                    priority=100,
                    target=TargetSelector(label="horn"),
                    action=ActionType.PRESERVE,
                ),
                TransformOperation(
                    op_id="b",
                    order=2,
                    priority=40,
                    target=TargetSelector(label="horn"),
                    action=ActionType.SUPPRESS,
                ),
            ],
        )

    # PRIORITY_DESC resolves conflict cleanly with warning
    prio_plan = TransformationPlan(
        plan_id="c3",
        recording_id="rec",
        conflict_policy=ConflictPolicy.PRIORITY_DESC,
        operations=[
            TransformOperation(
                op_id="keep",
                order=1,
                priority=40,
                target=TargetSelector(label="horn"),
                action=ActionType.PRESERVE,
            ),
            TransformOperation(
                op_id="cut",
                order=2,
                priority=90,
                target=TargetSelector(label="horn"),
                action=ActionType.SUPPRESS,
            ),
        ],
    )
    resolved, warnings = prio_plan.resolve_operations()
    assert [op.op_id for op in resolved] == ["cut"]
    assert any("Resolved conflict" in w for w in warnings)

    # PRESERVE_OVERRIDES always keeps preserve
    preserve_plan = prio_plan.model_copy(update={"conflict_policy": ConflictPolicy.PRESERVE_OVERRIDES})
    resolved_p, _ = preserve_plan.resolve_operations()
    assert [op.op_id for op in resolved_p] == ["keep"]

    # PRESERVE_OVERRIDES resolves cleanly even at equal priority (F-06)
    preserve_eq = TransformationPlan(
        plan_id="c3_eq",
        recording_id="rec",
        conflict_policy=ConflictPolicy.PRESERVE_OVERRIDES,
        operations=[
            TransformOperation(
                op_id="keep",
                order=1,
                priority=50,
                target=TargetSelector(label="horn"),
                action=ActionType.PRESERVE,
            ),
            TransformOperation(
                op_id="cut",
                order=2,
                priority=50,
                target=TargetSelector(label="horn"),
                action=ActionType.SUPPRESS,
            ),
        ],
    )
    resolved_eq, _ = preserve_eq.resolve_operations()
    assert [op.op_id for op in resolved_eq] == ["keep"]

    # EXPLICIT_TARGET_WINS prefers narrower target over higher-priority broad rule (F-07)
    explicit_plan = TransformationPlan(
        plan_id="c3_exp",
        recording_id="rec",
        conflict_policy=ConflictPolicy.EXPLICIT_TARGET_WINS,
        operations=[
            TransformOperation(
                op_id="broad_keep",
                order=1,
                priority=95,
                target=TargetSelector(label="horn"),
                action=ActionType.PRESERVE,
            ),
            TransformOperation(
                op_id="scoped_cut",
                order=2,
                priority=40,
                target=TargetSelector(
                    label="horn",
                    time_ranges=[TimeSpan(start_s=1.0, end_s=2.0)],
                ),
                action=ActionType.SUPPRESS,
            ),
        ],
    )
    resolved_exp, warnings_exp = explicit_plan.resolve_operations()
    assert [op.op_id for op in resolved_exp] == ["scoped_cut"]
    assert any("Resolved conflict" in w for w in warnings_exp)

    # EXPLICIT_TARGET_WINS with identical specificity AND priority is rejected
    with pytest.raises(PydanticValidationError):
        TransformationPlan(
            plan_id="c3_tie",
            recording_id="rec",
            conflict_policy=ConflictPolicy.EXPLICIT_TARGET_WINS,
            operations=[
                TransformOperation(
                    op_id="a",
                    order=1,
                    priority=50,
                    target=TargetSelector(label="horn"),
                    action=ActionType.PRESERVE,
                ),
                TransformOperation(
                    op_id="b",
                    order=2,
                    priority=50,
                    target=TargetSelector(label="horn"),
                    action=ActionType.SUPPRESS,
                ),
            ],
        )

    # Empty time_ranges=[] is rejected; None explicitly means full recording (F-12)
    with pytest.raises(PydanticValidationError):
        TransformationPlan(
            plan_id="c_empty",
            recording_id="rec",
            operations=[
                TransformOperation(
                    op_id="a",
                    order=1,
                    target=TargetSelector(label="horn", time_ranges=[]),
                    action=ActionType.SUPPRESS,
                )
            ],
        )

    # Disjoint time ranges on same target do NOT conflict
    disjoint = TransformationPlan(
        plan_id="c4",
        recording_id="rec",
        conflict_policy=ConflictPolicy.REJECT_HARD_CONFLICT,
        operations=[
            TransformOperation(
                op_id="a",
                order=1,
                priority=50,
                target=TargetSelector(
                    label="horn", time_ranges=[TimeSpan(start_s=0.0, end_s=1.0)]
                ),
                action=ActionType.PRESERVE,
            ),
            TransformOperation(
                op_id="b",
                order=2,
                priority=50,
                target=TargetSelector(
                    label="horn", time_ranges=[TimeSpan(start_s=2.0, end_s=3.0)]
                ),
                action=ActionType.SUPPRESS,
            ),
        ],
    )
    assert len(disjoint.resolve_operations()[0]) == 2
