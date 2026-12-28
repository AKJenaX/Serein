# SEREIN

**Intelligent Acoustic Transformation Engine** — Phase 2B: Acoustic Intelligence, Environmental Sound Recognition & Temporal Event Detection.

SEREIN understands arbitrary environmental audio recordings to enable controllable, component-level acoustic transformation. Completed layers:

- **Phase 1 — Foundation & Audio Ingestion:** Safe upload validation, immutable original preservation, strict FFmpeg `pcm_s16le` 44.1 kHz canonical WAV conversion, FFprobe metadata, waveform peak envelopes, SQLite + local storage, and React playback console.
- **Phase 2A — Core Audio Contracts, DSP & Signal Integrity:** `AudioRef`/`AudioBuffer`/`TimeSpan`/`FreqBand`, versioned `TransformationPlan` validation, modular engine protocols, float32 SciPy DSP transformations with dynamic true-peak limiting, safe typed FFmpeg filtergraph execution, deterministic signal-integrity evaluation, Alembic baseline migration, and `ThreadPoolExecutor` job runner.
- **Phase 2B — Acoustic Intelligence:** Vectorized SciPy/NumPy acoustic profiling, Google YAMNet CPU sound-event detection via `ai-edge-litert`, temporal hysteresis segmentation, additive Alembic migration `0002`, paginated analysis APIs, and interactive React timeline.
- **Phase 2C — Acoustic Component Intelligence:** Explicit 521-label AudioSet semantic taxonomy (`12` categories), strongly validated `AcousticComponent` domain model, `O(N log N)` temporal component aggregation preserving distinct class identities and occurrence evidence, bounded streaming `time_window_mixture` acoustic characterization (incl. spectral flatness and temporal variability), explainable category-neutral prioritization, additive migration `0003`, fault-isolated enrichment, `GET /api/v1/analysis/jobs/{job_id}/components`, and React `AcousticComponentsPanel`.

> **Important distinction:** YAMNet classifies sound classes present in a **mixed** waveform using uncalibrated AudioSet scores. It does **not** perform neural source separation or generative replacement (reserved for later phases).

---

## Prerequisites

- **Python 3.12** (recommended via `uv`; do not rely on system Python 3.14 for audio ML stacks)
- **[uv](https://docs.astral.sh/uv/)**
- **Node.js 22+** and **npm 10+**
- **FFmpeg & FFprobe** available on `PATH` (or configured via `SEREIN_FFMPEG_PATH` / `SEREIN_FFPROBE_PATH`)

Install FFmpeg on Windows (Essentials build):

```powershell
winget install --id Gyan.FFmpeg.Essentials --exact
```

Verify FFmpeg in a new shell:

```powershell
ffmpeg -version
ffprobe -version
```

---

## Repository Structure

```text
Serein/
├── backend/
│   ├── pyproject.toml           # uv-managed Python 3.12 project
│   ├── .env.example             # Backend environment variables template
│   ├── src/serein/
│   │   ├── api/                 # FastAPI router, routes, schemas, DI, error handlers
│   │   ├── core/                # Config (pydantic-settings), exceptions, logging
│   │   ├── domain/              # Enums and immutable audio value objects
│   │   ├── db/                  # SQLAlchemy 2 ORM models, SQLite engine/pragmas
│   │   ├── storage/             # StorageBackend protocol & local filesystem store
│   │   ├── jobs/                # ProcessingJob lifecycle service
│   │   ├── audio/               # Validation, FFmpeg client, processor, ingestion pipeline
│   │   └── services/            # RecordingService orchestration
│   └── tests/                   # Synthetic fixture generators + pytest suite
├── frontend/
│   ├── package.json
│   ├── .env.example             # Frontend environment variables template
│   ├── vite.config.ts           # Dev server + /api proxy to 127.0.0.1:8000
│   └── src/                     # React + TypeScript studio console
└── docs/
    ├── architecture.md
    ├── api.md
    └── adr/
```

Audio uploads, canonical WAVs, waveform JSON caches, and the SQLite database are stored under `backend/data/` (gitignored and outside `frontend/`).

---

## Backend Setup & Run

```powershell
cd backend
uv sync --python 3.12
Copy-Item .env.example .env   # Optional; sensible defaults work out of the box
.\.venv\Scripts\uvicorn.exe serein.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

Health check: `http://127.0.0.1:8000/api/v1/health`

---

## Frontend Setup & Run

In a second terminal:

```powershell
cd frontend
npm install
Copy-Item .env.example .env   # Optional; leave VITE_API_BASE_URL empty to use Vite proxy
npm run dev
```

Open: `http://localhost:5173`

Production typecheck & build check:

```powershell
npm run build
```

---

## Running Tests

Backend tests use deterministic synthetic audio fixtures generated in memory/temp directories (no large binary audio fixtures committed to Git). FFmpeg and FFprobe must be available on `PATH`:

```powershell
cd backend
.\.venv\Scripts\pytest.exe -v
```

---

## Environment Variables

### Backend (`backend/.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SEREIN_APP_NAME` | `SEREIN API` | Application display name |
| `SEREIN_APP_ENV` | `development` | Environment label (`development`, `test`, `production`) |
| `SEREIN_DEBUG` | `false` | Enables verbose debug logging |
| `SEREIN_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed browser origins |
| `SEREIN_DATABASE_URL` | `sqlite:///./data/serein.db` | SQLAlchemy database URL (resolved relative to `backend/`) |
| `SEREIN_STORAGE_ROOT` | `./data/storage` | Local filesystem storage directory (outside frontend) |
| `SEREIN_MAX_UPLOAD_BYTES` | `52428800` | Maximum upload size in bytes (50 MiB) |
| `SEREIN_MIN_DURATION_SECONDS` | `0.1` | Minimum accepted audio duration |
| `SEREIN_MAX_DURATION_SECONDS` | `600.0` | Maximum accepted audio duration (10 minutes) |
| `SEREIN_CANONICAL_SAMPLE_RATE_HZ` | `44100` | Target canonical WAV sample rate |
| `SEREIN_CANONICAL_MAX_CHANNELS` | `2` | Max canonical channels (preserves mono/stereo; downmixes >2 ch) |
| `SEREIN_WAVEFORM_PEAKS_BINS` | `800` | Target `[min, max]` envelope bins per recording |
| `SEREIN_FFMPEG_PATH` | *(empty)* | Explicit path to `ffmpeg`; empty resolves from `PATH` |
| `SEREIN_FFPROBE_PATH` | *(empty)* | Explicit path to `ffprobe`; empty resolves from `PATH` |
| `SEREIN_FFMPEG_TIMEOUT_SECONDS` | `120` | Subprocess timeout for FFmpeg/FFprobe calls |
| `SEREIN_ANALYSIS_MAX_FRAME_BINS` | `240` | Max downsampled time bins per frame-level acoustic feature |
| `SEREIN_SPECTROGRAM_N_MELS` | `64` | Number of mel bands for log-mel spectrogram previews |
| `SEREIN_SPECTROGRAM_MAX_FRAMES` | `300` | Max time columns for log-mel spectrogram previews |
| `SEREIN_YAMNET_ENABLED` | `true` | Enable/disable local CPU YAMNet event detection |
| `SEREIN_YAMNET_MODEL_PATH` | `./models/yamnet/yamnet.tflite` | Path to MediaPipe YAMNet `.tflite` model (gitignored) |
| `SEREIN_YAMNET_CLASS_MAP_PATH` | `./models/yamnet/yamnet_class_map.csv` | Path to AudioSet 521-class label CSV (gitignored) |
| `SEREIN_YAMNET_EXPECTED_SHA256` | *(empty)* | Optional 64-hex SHA-256 integrity pin verified before loading the `.tflite` model |

### Frontend (`frontend/.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | *(empty)* | Backend origin; keep empty in Vite dev to use the `/api` proxy |

---

## Documentation

- [Architecture Overview](docs/architecture.md)
- [API Reference](docs/api.md)
- [Phase 2B — Acoustic Intelligence & YAMNet](docs/phase-2b-acoustic-intelligence.md)
- [Phase 2C — Acoustic Component Intelligence](docs/phase-2c-source-understanding.md)
- [ADR 0001 — Phase 1 Foundation Stack](docs/adr/0001-phase1-foundation.md)
- [ADR 0002 — Canonical Audio Format](docs/adr/0002-canonical-audio-format.md)

---

## Git Repository

- Default branch: `main`
- Remote `origin`: `https://github.com/AKJenaX/Serein.git`
