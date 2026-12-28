# SEREIN API Reference (v1)

Base prefix: `/api/v1`

## Error Envelope

All errors return a consistent JSON structure:

```json
{
  "error": {
    "code": "UNSUPPORTED_AUDIO_FORMAT",
    "message": "Unsupported file extension '.txt'. Supported formats: .flac, .m4a, .mp3, .wav.",
    "details": {}
  }
}
```

Common error codes: `UNSUPPORTED_AUDIO_FORMAT` (415), `FILE_TOO_LARGE` (413), `CORRUPTED_AUDIO` / `INVALID_AUDIO_SIGNATURE` / `FORMAT_MISMATCH` / `CORRUPTED_AUDIO_STREAM` / `DURATION_TOO_SHORT` / `DURATION_TOO_LONG` / `EMPTY_FILE` (422), `RECORDING_NOT_FOUND` / `AUDIO_FILE_NOT_FOUND` (404), `FFMPEG_NOT_AVAILABLE` (503).

---

## `GET /api/v1/health`

Reports database, storage, and FFmpeg/FFprobe readiness. Returns `200 OK` when healthy, or `503 Service Unavailable` with `"status": "degraded"` if a required subsystem is unavailable.

```json
{
  "status": "ok",
  "service": "SEREIN API",
  "version": "0.1.0",
  "environment": "development",
  "database_ready": true,
  "storage_ready": true,
  "ffmpeg_available": true,
  "ffprobe_available": true,
  "ffmpeg_version": "ffmpeg version ...",
  "ffprobe_version": "ffprobe version ..."
}
```

---

## `POST /api/v1/recordings`

Ingests an uploaded audio file (`multipart/form-data`).

- `file` (required): `.wav`, `.mp3`, `.flac`, or `.m4a`
- `title` (optional): display title (defaults to filename stem)

Returns `201 Created` with `RecordingDetailResponse` including `metadata`, `latest_job`, and `waveform`.

```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "title": "Street Traffic Morning",
  "original_filename": "traffic.mp3",
  "extension": ".mp3",
  "mime_type": "audio/mpeg",
  "file_size_bytes": 124560,
  "sha256_hash": "...",
  "status": "ready",
  "error_message": null,
  "created_at": "2026-12-28T13:45:00+00:00",
  "updated_at": "2026-12-28T13:45:00+00:00",
  "audio_url": "/api/v1/recordings/550e8400-e29b-41d4-a716-446655440000/audio?variant=canonical",
  "original_audio_url": "/api/v1/recordings/550e8400-e29b-41d4-a716-446655440000/audio?variant=original",
  "metadata": {
    "format_name": "mp3",
    "codec_name": "mp3",
    "duration_seconds": 12.4,
    "sample_rate_hz": 44100,
    "channels": 2,
    "channel_layout": "stereo",
    "bit_depth": null,
    "bit_rate_bps": 128000,
    "sample_count": 546840,
    "canonical_codec": "pcm_s16le",
    "canonical_sample_rate_hz": 44100,
    "canonical_channels": 2,
    "canonical_bit_depth": 16,
    "canonical_size_bytes": 2187404,
    "peak_dbfs": -1.42,
    "rms_dbfs": -15.88
  },
  "latest_job": {
    "id": "...",
    "job_type": "ingest",
    "status": "succeeded",
    "stage": "completed",
    "progress_pct": 100,
    "error_message": null,
    "started_at": "...",
    "completed_at": "...",
    "created_at": "...",
    "updated_at": "..."
  },
  "waveform": {
    "bin_count": 800,
    "duration_seconds": 12.4,
    "sample_rate_hz": 44100,
    "channels": 2,
    "peak_dbfs": -1.42,
    "rms_dbfs": -15.88,
    "peaks": [[-0.12, 0.14], ...]
  }
}
```

---

## `GET /api/v1/recordings`

Lists ingested recordings ordered newest-first (omits heavy `waveform.peaks` arrays for fast listing).

Query params:
- `limit` (default `50`, min `1`, max `200`)
- `offset` (default `0`, min `0`)

Returns `200 OK`: `{ "items": [...], "total": 1, "limit": 50, "offset": 0 }`.

---

## `GET /api/v1/recordings/{recording_id}`

Returns `200 OK` with full `RecordingDetailResponse` (including `metadata`, `latest_job`, and `waveform`), or `404` if not found.

---

## `GET /api/v1/recordings/{recording_id}/audio`

Streams stored audio with `Content-Disposition: inline` and HTTP byte-range support (`Accept-Ranges: bytes`, `206 Partial Content`) for browser seeking.

Query params:
- `variant`: `canonical` (default, `audio/wav`, `pcm_s16le`) or `original` (preserved untouched upload).

Returns `200 OK` / `206 Partial Content`, or `404` if the recording or file variant is missing.

---

## `DELETE /api/v1/recordings/{recording_id}`

Deletes the recording's database records (cascading `audio_metadata` and `processing_jobs`) and removes all stored files under `recordings/{recording_id}/`.

Returns `204 No Content`, or `404` if not found.
