from fastapi import APIRouter, Body, Depends, Query, status
from pydantic import BaseModel, ConfigDict, Field

from serein.api.deps import get_analysis_service, get_component_service
from serein.api.schemas import ErrorResponse, ProcessingJobResponse
from serein.domain.analysis import (
    AcousticAnalysisRequest,
    AcousticProfile,
    EventDetectionConfig,
    EventDetectionResult,
)
from serein.domain.components import ComponentListResponse
from serein.services.analysis import AnalysisService
from serein.services.component_service import ComponentService

router = APIRouter(tags=["analysis"])


class CombinedAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    acoustic: AcousticAnalysisRequest | None = None
    events: EventDetectionConfig | None = None


class CombinedAnalysisResponse(BaseModel):
    recording_id: str
    acoustic_job: ProcessingJobResponse
    events_job: ProcessingJobResponse | None = None
    warnings: list[str] = Field(default_factory=list)


@router.post(
    "/recordings/{recording_id}/analysis/acoustic",
    response_model=ProcessingJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
)
def start_acoustic_analysis(
    recording_id: str,
    payload: AcousticAnalysisRequest | None = Body(default=None),
    service: AnalysisService = Depends(get_analysis_service),
) -> ProcessingJobResponse:
    job = service.start_acoustic_analysis(recording_id, payload)
    return ProcessingJobResponse.model_validate(job)


@router.post(
    "/recordings/{recording_id}/analysis/events",
    response_model=ProcessingJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def start_event_detection(
    recording_id: str,
    payload: EventDetectionConfig | None = Body(default=None),
    service: AnalysisService = Depends(get_analysis_service),
) -> ProcessingJobResponse:
    job = service.start_event_detection(recording_id, payload)
    return ProcessingJobResponse.model_validate(job)


@router.post(
    "/recordings/{recording_id}/analysis",
    response_model=CombinedAnalysisResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
)
def start_combined_analysis(
    recording_id: str,
    payload: CombinedAnalysisRequest | None = Body(default=None),
    service: AnalysisService = Depends(get_analysis_service),
) -> CombinedAnalysisResponse:
    req = payload or CombinedAnalysisRequest()
    acoustic_job, events_job, warnings = service.start_combined_analysis(
        recording_id,
        acoustic_request=req.acoustic,
        event_config=req.events,
    )
    return CombinedAnalysisResponse(
        recording_id=recording_id,
        acoustic_job=ProcessingJobResponse.model_validate(acoustic_job),
        events_job=ProcessingJobResponse.model_validate(events_job)
        if events_job is not None
        else None,
        warnings=warnings,
    )


@router.get(
    "/analysis/jobs/{job_id}",
    response_model=ProcessingJobResponse,
    responses={404: {"model": ErrorResponse}},
)
def get_analysis_job(
    job_id: str,
    service: AnalysisService = Depends(get_analysis_service),
) -> ProcessingJobResponse:
    job = service.get_job(job_id)
    return ProcessingJobResponse.model_validate(job)


@router.get(
    "/recordings/{recording_id}/analysis/acoustic",
    response_model=AcousticProfile,
    responses={404: {"model": ErrorResponse}},
)
def get_acoustic_profile(
    recording_id: str,
    service: AnalysisService = Depends(get_analysis_service),
) -> AcousticProfile:
    return service.get_acoustic_profile(recording_id)


@router.get(
    "/recordings/{recording_id}/analysis/events",
    response_model=EventDetectionResult,
    responses={404: {"model": ErrorResponse}},
)
def get_event_detection(
    recording_id: str,
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    class_name: str | None = Query(default=None, max_length=128),
    service: AnalysisService = Depends(get_analysis_service),
) -> EventDetectionResult:
    return service.get_event_detection(
        recording_id,
        limit=limit,
        offset=offset,
        class_name=class_name,
    )


@router.get(
    "/analysis/jobs/{job_id}/components",
    response_model=ComponentListResponse,
    responses={
        404: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
)
def get_job_components(
    job_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    category: str | None = Query(default=None, max_length=64),
    min_confidence: float | None = Query(default=None, ge=0.0, le=1.0, allow_inf_nan=False),
    start_s: float | None = Query(default=None, ge=0.0, allow_inf_nan=False),
    end_s: float | None = Query(default=None, gt=0.0, allow_inf_nan=False),
    component_service: ComponentService = Depends(get_component_service),
) -> ComponentListResponse:
    return component_service.get_components_for_job(
        job_id,
        limit=limit,
        offset=offset,
        category=category,
        min_confidence=min_confidence,
        start_s=start_s,
        end_s=end_s,
    )
