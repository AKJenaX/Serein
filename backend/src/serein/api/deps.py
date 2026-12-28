from collections.abc import Generator

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from serein.audio.engines.analysis_scipy import ScipyAcousticAnalysisEngine
from serein.audio.engines.base import (
    AudioTransformationEngine,
    GenerativeAudioEngine,
    SourceSeparationEngine,
)
from serein.audio.engines.events_yamnet import YamnetSoundEventEngine
from serein.audio.ffmpeg import FFmpegClient
from serein.audio.ingestion import AudioIngestionPipeline
from serein.audio.processing import AudioProcessor
from serein.core.config import Settings
from serein.jobs.runner import BackgroundJobRunner
from serein.jobs.service import JobService
from serein.services.analysis import AnalysisService
from serein.services.component_service import ComponentService
from serein.services.recordings import RecordingService
from serein.storage.base import StorageBackend


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_storage(request: Request) -> StorageBackend:
    return request.app.state.storage


def get_ffmpeg_client(request: Request) -> FFmpegClient:
    return request.app.state.ffmpeg_client


def get_audio_processor(request: Request) -> AudioProcessor:
    return request.app.state.audio_processor


def get_ingestion_pipeline(request: Request) -> AudioIngestionPipeline:
    return request.app.state.ingestion_pipeline


def get_transformation_engine(request: Request) -> AudioTransformationEngine:
    return request.app.state.transformation_engine


def get_separation_engine(request: Request) -> SourceSeparationEngine:
    return request.app.state.separation_engine


def get_generative_engine(request: Request) -> GenerativeAudioEngine:
    return request.app.state.generative_engine


def get_job_runner(request: Request) -> BackgroundJobRunner:
    return request.app.state.job_runner


def get_acoustic_engine(request: Request) -> ScipyAcousticAnalysisEngine:
    return request.app.state.acoustic_engine


def get_event_engine(request: Request) -> YamnetSoundEventEngine:
    return request.app.state.event_engine


def get_db_session(request: Request) -> Generator[Session, None, None]:
    session_factory = request.app.state.session_factory
    session: Session = session_factory()
    try:
        yield session
    finally:
        session.close()


def get_component_service(
    request: Request,
    session: Session = Depends(get_db_session),
    storage: StorageBackend = Depends(get_storage),
) -> ComponentService:
    return ComponentService(
        session=session,
        session_factory=request.app.state.session_factory,
        storage=storage,
    )


def get_analysis_service(
    request: Request,
    session: Session = Depends(get_db_session),
    storage: StorageBackend = Depends(get_storage),
    job_runner: BackgroundJobRunner = Depends(get_job_runner),
    acoustic_engine: ScipyAcousticAnalysisEngine = Depends(get_acoustic_engine),
    event_engine: YamnetSoundEventEngine = Depends(get_event_engine),
    component_service: ComponentService = Depends(get_component_service),
) -> AnalysisService:
    return AnalysisService(
        session=session,
        session_factory=request.app.state.session_factory,
        storage=storage,
        job_runner=job_runner,
        acoustic_engine=acoustic_engine,
        event_engine=event_engine,
        component_service=component_service,
    )


def get_recording_service(
    session: Session = Depends(get_db_session),
    storage: StorageBackend = Depends(get_storage),
    ingestion: AudioIngestionPipeline = Depends(get_ingestion_pipeline),
) -> RecordingService:
    return RecordingService(
        session=session,
        storage=storage,
        ingestion=ingestion,
        jobs=JobService(session),
    )
