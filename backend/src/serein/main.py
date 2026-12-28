from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from serein import __version__
from serein.api.errors import register_exception_handlers
from serein.api.router import api_router
from serein.audio.engines.analysis_scipy import ScipyAcousticAnalysisEngine
from serein.audio.engines.events_yamnet import YamnetSoundEventEngine
from serein.audio.engines.transform_dsp import ScipyDspTransformationEngine
from serein.audio.engines.unavailable import (
    UnavailableGenerativeAudioEngine,
    UnavailableSourceSeparationEngine,
)
from serein.audio.ffmpeg import FFmpegClient
from serein.audio.ingestion import AudioIngestionPipeline
from serein.audio.processing import AudioProcessor
from serein.core.config import Settings, get_settings
from serein.core.logging import configure_logging
from serein.db.session import build_engine, build_session_factory, init_db
from serein.jobs.runner import BackgroundJobRunner
from serein.storage.local import LocalFilesystemStorage


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory enabling clean configuration overrides in tests."""
    app_settings = settings or get_settings()
    configure_logging(debug=app_settings.debug)

    engine = build_engine(app_settings)
    session_factory = build_session_factory(engine)
    storage = LocalFilesystemStorage(app_settings.storage_root)
    ffmpeg_client = FFmpegClient(
        ffmpeg_path=app_settings.ffmpeg_path,
        ffprobe_path=app_settings.ffprobe_path,
        timeout_seconds=app_settings.ffmpeg_timeout_seconds,
    )
    audio_processor = AudioProcessor(
        ffmpeg_client,
        canonical_sample_rate_hz=app_settings.canonical_sample_rate_hz,
        canonical_max_channels=app_settings.canonical_max_channels,
        waveform_peaks_bins=app_settings.waveform_peaks_bins,
    )
    ingestion_pipeline = AudioIngestionPipeline(
        settings=app_settings,
        ffmpeg_client=ffmpeg_client,
        audio_processor=audio_processor,
    )
    acoustic_engine = ScipyAcousticAnalysisEngine(
        storage=storage,
        max_frame_bins=app_settings.analysis_max_frame_bins,
        spectrogram_n_mels=app_settings.spectrogram_n_mels,
        spectrogram_max_frames=app_settings.spectrogram_max_frames,
    )
    event_engine = YamnetSoundEventEngine(
        storage=storage,
        model_path=app_settings.yamnet_model_path,
        class_map_path=app_settings.yamnet_class_map_path,
        expected_sha256=app_settings.yamnet_expected_sha256,
        enabled=app_settings.yamnet_enabled,
    )
    transformation_engine = ScipyDspTransformationEngine()
    separation_engine = UnavailableSourceSeparationEngine()
    generative_engine = UnavailableGenerativeAudioEngine()
    job_runner = BackgroundJobRunner(
        session_factory,
        max_workers=app_settings.max_concurrent_jobs,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        init_db(engine)
        job_runner.mark_interrupted_jobs_failed()
        yield
        job_runner.shutdown(wait=True)
        event_engine.close()
        engine.dispose()

    app = FastAPI(
        title=app_settings.app_name,
        version=__version__,
        description="SEREIN Intelligent Acoustic Transformation Engine API",
        lifespan=lifespan,
    )

    app.state.settings = app_settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.storage = storage
    app.state.ffmpeg_client = ffmpeg_client
    app.state.audio_processor = audio_processor
    app.state.ingestion_pipeline = ingestion_pipeline
    app.state.acoustic_engine = acoustic_engine
    app.state.event_engine = event_engine
    app.state.transformation_engine = transformation_engine
    app.state.separation_engine = separation_engine
    app.state.generative_engine = generative_engine
    app.state.job_runner = job_runner

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Accept-Ranges", "Content-Range", "Content-Length", "Content-Disposition"],
    )

    register_exception_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()
