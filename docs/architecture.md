# SEREIN Architecture Overview (Phase 1–2B)

## Goals

SEREIN establishes a clean, modular, CPU-friendly foundation for environmental audio ingestion (Phase 1), float32 DSP contracts and signal-integrity evaluation (Phase 2A), and acoustic profiling + multi-label sound-event detection (Phase 2B), while keeping explicit seams for future phases (neural source separation, natural-language planning, generative replacement).

## System Diagram

```mermaid
flowchart LR
    UI["React + TypeScript + Vite\n(Upload, Waveform, Transport, Inspector)"]
    API["FastAPI (/api/v1)\nRoutes + Pydantic v2 + DI"]
    SVC["RecordingService\nOrchestration"]
    ING["AudioIngestionPipeline\nValidate -> Probe -> Convert -> Peaks"]
    FF["FFmpeg / FFprobe\n(subprocess, shell=False)"]
    JOB["JobService\nProcessingJob lifecycle"]
    STORE[("StorageBackend\nLocalFilesystemStorage\nbackend/data/storage/")]
    DB[("SQLite (SQLAlchemy 2)\nrecordings, audio_metadata,\nprocessing_jobs")]

    UI -->|"/api/v1/* (XHR / fetch)"| API
    API --> SVC
    SVC --> ING
    ING --> FF
    SVC --> JOB
    SVC --> STORE
    SVC --> DB
    JOB --> DB
```

## Module Responsibilities

| Module | Responsibility |
| :--- | :--- |
| `serein.core` | `Settings` via `pydantic-settings`, typed domain exception hierarchy (`SereinError`), logging setup. |
| `serein.domain` | Enums (`RecordingStatus`, `JobStatus`, `JobType`, `AudioVariant`) and immutable dataclasses (`ProbedAudioInfo`, `CanonicalAudioInfo`, `WaveformData`). |
| `serein.db` | SQLAlchemy 2 `DeclarativeBase`, ORM entities (`Recording`, `AudioMetadata`, `ProcessingJob`), engine factory with SQLite `WAL`, `foreign_keys=ON`, and `busy_timeout`. |
| `serein.storage` | `StorageBackend` `Protocol` and `LocalFilesystemStorage` with strict path-traversal rejection. |
| `serein.jobs` | `JobService` tracking `queued -> running -> succeeded | failed` states with timestamps and error strings. |
| `serein.audio.validation` | Filename sanitization, extension/MIME allowlist, magic-byte inspection, FFprobe format-token verification, video-stream rejection (while permitting `attached_pic` album art), sample-rate/channel/duration bounds. |
| `serein.audio.ffmpeg` | Safe `FFmpegClient` resolving binaries, executing with `shell=False` and timeouts, probing metadata JSON, and strictly decoding (`-xerror`) to `pcm_s16le` WAV. |
| `serein.audio.processing` | `AudioProcessor` driving canonical conversion and chunked streaming waveform peak extraction (`[min, max]` envelope + peak/RMS dBFS) using Python stdlib `wave` and `array`. |
| `serein.audio.ingestion` | `AudioIngestionPipeline` coordinating chunked streaming write with SHA-256 hashing and immediate size-limit abort inside an isolated temp workspace. |
| `serein.services.recordings` | `RecordingService` coordinating immutable storage writes, DB transaction commit, rollback cleanup on failure, listing, audio retrieval, and deletion. |
| `serein.audio.engines.analysis_scipy` | `ScipyAcousticAnalysisEngine` implementing `AudioAnalysisEngine`: vectorized time/spectral descriptors, ecoacoustic indices (ACI, spectral entropy), LUFS, silence regions, and compact log-mel preview. |
| `serein.audio.engines.events_yamnet` | `YamnetSoundEventEngine` implementing `SoundEventEngine` over a `FrameClassifierRuntime` protocol (`LiteRTYamnetRuntime` via `ai-edge-litert`), with explicit unavailable states and zero fabricated outputs. |
| `serein.audio.events.segmentation` | Temporal smoothing, hysteresis thresholding, gap merging, min-duration filtering, and overlapping multi-label event construction. |
| `serein.jobs.runner` | `BackgroundJobRunner` (`ThreadPoolExecutor`) executing async jobs persisted in `processing_jobs` with shutdown safety and startup recovery. |
| `serein.services.analysis` | `AnalysisService` orchestrating background acoustic profiling, YAMNet detection, duplicate-job guarding (`409`), filesystem artifact persistence, and transactional SQLite updates. |
| `serein.domain.taxonomy` | Explicit deterministic semantic taxonomy covering all 521 AudioSet labels (12 stable categories, unknown fallback). |
| `serein.domain.components` | Strictly validated `AcousticComponent`, `ComponentOccurrence`, `AcousticCharacteristics`, `ComponentPrioritization`, and `ComponentProvenance` contracts. |
| `serein.audio.components` | `O(N log N)` temporal component aggregator, bounded streaming `time_window_mixture` characterizer, and explainable category-neutral prioritizer. |
| `serein.repositories.components` | `ComponentRepository` for idempotent replacement and indexed SQL pagination/filtering. |
| `serein.services.component_service` | Fault-isolated Phase 2C enrichment orchestration persisting `component_enrichments`, `acoustic_components`, and `components.json` without corrupting Phase 2B detections. |
| `serein.api` | FastAPI routers, dependency injection (`deps.py`), Pydantic v2 DTOs (`schemas.py`), and global error envelope handlers (`errors.py`). |

## Storage Layout

Every accepted recording receives a UUIDv4 identifier and lives outside the frontend directory:

```text
backend/data/storage/
└── recordings/
    └── <recording_id>/
        ├── original.<ext>     # Byte-for-byte untouched source upload
        ├── canonical.wav      # 16-bit PCM WAV, 44.1 kHz, 1 or 2 channels
        ├── peaks.json         # Compact [min, max] waveform bins + peak/RMS dBFS
        └── analysis/          # Phase 2B derived artifacts (removed on recording delete)
            ├── profile.json
            ├── mel_spectrogram.json
            └── events.json
```

Original filenames are stored as metadata only and never used as filesystem paths.

## Failure & Atomicity Strategy

1. Invalid extension, MIME mismatch, oversized stream, magic-byte mismatch, container mismatch, corrupt frames, or out-of-range duration fail inside a temporary workspace before any database row or permanent storage file is created.
2. Once artifacts are validated and converted, persistence runs in a `try/except`: on any DB or storage exception, the DB transaction rolls back and the UUID storage prefix is deleted.
3. Deleting a recording removes DB records (cascading `audio_metadata` and `processing_jobs`) and deletes `recordings/<recording_id>/`.

## Extension Points for Future Phases

- **Phase 2 (DSP & Acoustic Profiling):** Read `canonical.wav` into float32 working buffers in memory, add `features.py` and `dsp/` modules, and record derivative renders under `recordings/<id>/renders/<render_id>.wav`.
- **Phase 3–4 (Analysis & Separation):** Add `AudioAnalyzer` and `SourceSeparator` protocols alongside an async worker queue backed by the existing `ProcessingJob` table.
- **Scale-out:** Swap `LocalFilesystemStorage` for an S3/R2 implementation of `StorageBackend`, and swap `SEREIN_DATABASE_URL` to PostgreSQL with Alembic migrations.
