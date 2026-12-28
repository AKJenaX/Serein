# ADR 0001: Phase 1 Foundation Stack

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

SEREIN is a greenfield project being developed on a Windows workstation with an AMD Ryzen 7 7730U CPU, 16 GB RAM, integrated Radeon graphics (no CUDA), and limited free disk space (~25 GB). The system default Python is 3.14, where audio ML wheel compatibility can lag.

## Decision

1. **Python 3.12 managed by `uv`:** Isolate all backend dependencies in `backend/.venv` using CPython 3.12 rather than system Python 3.14.
2. **Lean core dependencies:** Use FastAPI, Pydantic v2, pydantic-settings, SQLAlchemy 2, python-multipart, and Uvicorn only. Do not install PyTorch, Librosa, NumPy/SciPy, or model checkpoints during Phase 1.
3. **SQLite + Local Filesystem behind abstractions:** Persist metadata and job state in SQLite (`WAL` mode, `foreign_keys=ON`, `busy_timeout`). Store audio artifacts outside `frontend/` via the `StorageBackend` protocol (`LocalFilesystemStorage`). Defer PostgreSQL, Redis, and cloud storage until concurrency/deployment requirements justify them.
4. **React 19 + TypeScript + Vite:** Minimal frontend without heavy component kits, rendering real backend waveform peaks on an HTML5 `<canvas>` and playing audio via native `<audio>` with HTTP Range support.
5. **FFmpeg / FFprobe subprocess integration:** Delegate decoding, probing, and strict corruption detection (`-xerror`) to FFmpeg binaries invoked with `shell=False` and explicit timeouts.

## Consequences

- Fast, reproducible setup and low disk/RAM footprint on CPU-only hardware.
- Clean migration path: `StorageBackend` swaps to S3/R2, `DATABASE_URL` swaps to PostgreSQL, and `ProcessingJob` backs an async queue in later phases.
- Synchronous ingestion executes within the upload request in Phase 1; longer files and neural workloads will require background workers starting in Phase 3.
