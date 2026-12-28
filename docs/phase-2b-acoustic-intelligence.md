# SEREIN Phase 2B — Acoustic Intelligence, Sound Recognition & Temporal Event Detection

Phase 2B adds local CPU acoustic profiling and multi-label environmental sound-event detection behind the existing `AudioAnalysisEngine` and `SoundEventEngine` protocols, reusing `BackgroundJobRunner`, `LocalFilesystemStorage`, SQLite, and Alembic.

> **Critical distinction:** YAMNet classifies likely AudioSet sound classes in a **mixed** waveform. It does **not** separate or isolate individual sound sources. All event confidence values are **uncalibrated model scores**, not source-separation confidence or calibrated probabilities.

---

## Architecture Overview

```text
canonical.wav (44.1 kHz, 1-2 ch)
   ├── ScipyAcousticAnalysisEngine  (AudioAnalysisEngine)
   │      ├── profile.json          (summary + 8 frame-level series + bands + silence)
   │      ├── mel_spectrogram.json  (compact 64×≤300 log-mel preview artifact)
   │      └── audio_analyses table  (metadata, storage keys, compact summary_json)
   │
   └── YamnetSoundEventEngine       (SoundEventEngine)
          ├── Mono downmix + soxr HQ resample to 16 kHz float32
          ├── Fixed 15,600-sample frames (0.975 s) with configurable hop (default 0.48 s)
          ├── LiteRTYamnetRuntime (ai-edge-litert CPU XNNPACK delegate, lazy-loaded)
          ├── Temporal hysteresis segmentation (overlapping multi-label events)
          ├── events.json           (full EventDetectionResult artifact)
          └── event_detections + sound_events tables
```

Both engines execute off the FastAPI event loop inside the existing `ThreadPoolExecutor`-backed `BackgroundJobRunner` (`job_type="analyze"` and `job_type="detect_events"`). A module-level submission lock guards against duplicate concurrent jobs (`409 JOB_ALREADY_RUNNING`).

---

## Acoustic Feature Definitions

Implemented in `backend/src/serein/audio/engines/analysis_scipy.py` using vectorized NumPy, SciPy, and `pyloudnorm` (`librosa` and `scikit-maad` were intentionally skipped to avoid heavy transitive dependencies such as `numba`/`llvmlite`/`scikit-image`/`pandas`/`matplotlib`).

- **Summary metrics (channel-aware):**
  - `peak_amplitude` (linear), `peak_dbfs`, `rms_dbfs`, `crest_factor_db`
  - `integrated_lufs` (ITU-R BS.1770 via `pyloudnorm`; `None` for clips < 0.4 s or ≤ -70 LUFS)
  - `dynamic_range_db` (P95 − P10 of active frames above −90 dBFS)
  - `dc_offset` (worst absolute per-channel mean, never averaged across opposite-polarity stereo)
  - `stereo_correlation` (Pearson L/R correlation for stereo only; `None` for mono or silent channel)
  - `silence_ratio` (fraction of frames below `silence_threshold_dbfs`)
  - `acoustic_complexity_index` (Pieretti et al. 2011, pure NumPy)
  - `spectral_entropy` (normalized Shannon entropy `[0, 1]` of mean power spectrum)
- **Channel policy:**
  - Time-domain energy features (`rms_energy`, `energy_progression`, `peak_amplitude`, `silence_regions`, `silence_ratio`, `dynamic_range_db`) use multichannel power averaging across all channels so opposite-polarity (anti-phase) stereo never cancels to false silence.
  - Spectral descriptors and mel previews use incoherent channel-averaged power spectra (`"stereo_incoherent_power_average"` for stereo; `"mono_native"` for mono). `zero_crossing_rate` is averaged across channels.
- **Bounded-memory chunked STFT:** Processes frames in chunks (default `512` frames, auto-scaled under a `64 MiB` working budget and capped at `150,000` frames). Boundary magnitude spectra carry across chunks for exact `spectral_flux` and ACI continuity. `n_fft` must be a power of 2 and `hop_length >= max(64, n_fft // 8)`.
- **Summary metrics (channel-aware):**
  - `peak_amplitude` (linear), `peak_dbfs`, `rms_dbfs`, `crest_factor_db`
  - `integrated_lufs` (ITU-R BS.1770 via `pyloudnorm`; `None` for clips < 0.4 s or ≤ -70 LUFS)
  - `dynamic_range_db` (P95 − P10 of active frames above −90 dBFS)
  - `dc_offset` (worst absolute per-channel mean, never averaged across opposite-polarity stereo)
  - `stereo_correlation` (Pearson L/R correlation for stereo only; `None` for mono or silent channel)
  - `silence_ratio` (fraction of frames below `silence_threshold_dbfs`)
  - `acoustic_complexity_index` (thresholded spectral modulation index excluding bins below `max(1e-5 * num_frames, 1e-3 * max(bin_sums))`, i.e., `>= -100 dB` mean mag and within `60 dB` of peak bin, preventing floating-point leakage inflation; no ecological claim beyond this relative index)
  - `spectral_entropy` (scale-invariant normalized Shannon entropy `[0, 1]` of mean power spectrum; measures flatness, not loudness)
- **Frequency distribution:** Normalized power share across 7 bands from 20 Hz to Nyquist (`sub_bass` through `brilliance`); energy below 20 Hz (e.g., DC / infrasonic rumble) is intentionally unbinned.
- **Log-mel spectrogram preview:** Area-normalized triangular mel filterbank (`n_mels=64`, ≤ `300` time bins) with nearest-bin fallback so coarse FFT resolutions (`n_fft=256` at 22.05/44.1/48 kHz) never leave dead-zero rows, clamped cleanly for pure silence (`-120.0` to `-100.0` dB). Stale `mel_spectrogram.json` artifacts are deleted after DB commit when re-run with `generate_spectrogram=False`.

---

## YAMNet Runtime & Model Acquisition

### Runtime

- Package: `ai-edge-litert>=2.5.0,<3.0` (installed `2.5.0` via `uv sync --python 3.12`)
- Rationale: Native Windows Python 3.12 CPU wheels with XNNPACK delegate; avoids installing full TensorFlow or PyTorch (~1–2 GB) and requires zero CUDA.
- Adapter: `backend/src/serein/audio/engines/events_yamnet.py` (`YamnetSoundEventEngine` + `FrameClassifierRuntime` protocol + `LiteRTYamnetRuntime`).
- Lazy loading: FastAPI starts cleanly even if the `.tflite` artifact is missing or `SEREIN_YAMNET_ENABLED=false`. Public status endpoints expose only availability and filename (never full host filesystem paths).

### Official Artifact & Checksums

Download into the gitignored directory `backend/models/yamnet/` (never commit `.tflite` weights):

| File | Size | SHA-256 | Source URL |
| :--- | ---: | :--- | :--- |
| `yamnet.tflite` | 4,126,810 bytes | `4D8B4A53282DC83EF04E3E7DBC4FBC98082E34E44ED798E16C3A0CDD4C584FAF` | `https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite` |
| `yamnet_class_map.csv` | 14,096 bytes | `CDF24D193E196D9E95912A2667051AE203E92A2BA09449218CCB40EF787C6DF2` | `https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv` |

PowerShell download command (from repository root):

```powershell
New-Item -ItemType Directory -Force backend\models\yamnet | Out-Null
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite" -OutFile "backend\models\yamnet\yamnet.tflite"
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv" -OutFile "backend\models\yamnet\yamnet_class_map.csv"
Get-FileHash backend\models\yamnet\yamnet.tflite, backend\models\yamnet\yamnet_class_map.csv -Algorithm SHA256
```

### Verified Tensor Contract & License

- **License:** Apache 2.0 (Google MediaPipe YAMNet float32/1 bundle). Trained on Google AudioSet (standard dataset-provenance note; verify downstream redistribution obligations for commercial deployments).
- **Input tensor:** `waveform_binary` (index `0`), shape `(15600,)`, dtype `float32`, unquantized mono 16 kHz waveform in `[-1.0, 1.0]` (0.975 s window).
- **Output tensor:** `tower0/network/layer32/final_output` (index `120`), shape `(1, 521)`, dtype `float32`.
- **Label alignment:** All 521 `display_name` entries in `yamnet_class_map.csv` were verified to match the embedded `yamnet_label_list.txt` inside the `.tflite` bundle index-for-index (`exact_match=True`, 0 diffs).

---

## Temporal Event Segmentation

Implemented in `backend/src/serein/audio/events/segmentation.py`:

1. **Temporal smoothing:** Centered moving-average filter (`smoothing_window_frames`, odd clamped, edge padded).
2. **Hysteresis thresholding:** Per-class activation at `score >= threshold` and release at `score < min(release_threshold, threshold)`.
3. **Time mapping & clamping:** Frame spans `[f0, f1]` map to `[f0 * hop_seconds, min(duration, f1 * hop_seconds + window_seconds)]`.
4. **Gap merging:** Adjacent same-class segments separated by `<= merge_gap_s` merge into one span.
5. **Minimum-duration filtering:** Segments shorter than `min_duration_s` are discarded.
6. **Score aggregation:** `confidence = 0.5 * peak_score + 0.5 * mean_score` (raw uncalibrated scores over `[f0, f1]`). Distinct from frame-level scores and documented via `EVENT_CLASSIFICATION_DISCLAIMER`.
7. **Multi-label overlap:** Classes are segmented independently so overlapping events (e.g., speech + traffic + horn) coexist cleanly.

---

## Database & Migrations

Additive Alembic revision `0002_phase2b_acoustic_intelligence` (revises `0001_phase1_baseline`) adds three tables without modifying any Phase 1 table:

- `audio_analyses` (1:1 latest acoustic profile metadata + storage keys per `recording_id`)
- `event_detections` (1:1 latest detection run metadata, config, top classes, warnings, disclaimer payload)
- `sound_events` (1:N normalized temporal event segments indexed on `detection_id`, `recording_id`, `class_name`, `start_s`)

Schema parity with SQLAlchemy metadata is verified automatically via `alembic.autogenerate.compare_metadata` in `backend/tests/test_migrations.py`.

- **Optional SHA-256 verification:** Set `SEREIN_YAMNET_EXPECTED_SHA256` to pin a 64-hex digest verified **before** opening the `.tflite` artifact in LiteRT (cached by `(mtime_ns, size)`). Leave blank to allow updated/custom model versions.
- **Safety & lifecycle:** Non-finite model outputs (`NaN`/`±Inf`) are explicitly rejected (`INVALID_MODEL_OUTPUT`). Calling `LiteRTYamnetRuntime.predict_frame()` after `close()` raises `AnalysisError("RUNTIME_CLOSED")` instead of `AttributeError`.
- **Pagination:** `GET /api/v1/recordings/{id}/analysis/events` supports `limit` (`1..500`, default `200`), `offset`, and optional `class_name` filter, querying SQLite deterministically (`start_s ASC, confidence DESC, event_id ASC`).

---

## Performance & Footprint (Ryzen 7 7730U, CPU-only, Windows 11)

| Benchmark | Input Buffer | Wall Time | Peak `tracemalloc` | JSON Sizes |
| :--- | ---: | ---: | ---: | :--- |
| 30 s stereo (`2048`/`512`, *before* chunking) | 10.1 MiB | 2.73 s | 177.1 MiB | 33.7 KB / 115.1 KB |
| 30 s stereo (`2048`/`512`, *after* chunking) | 10.1 MiB | 3.35 s | **69.9 MiB** | — |
| 60 s stereo (`2048`/`512`, `chunk=512`) | 20.2 MiB | 4.94 s | **70.5 MiB** | 34.1 KB / 115.2 KB |
| 60 s stereo (`8192`/`1024`, `chunk=341`) | 20.2 MiB | 7.23 s | **182.3 MiB** | 34.1 KB / 115.2 KB |
| 600 s stereo (`2048`/`512`, `chunk=512`) | 201.9 MiB | 31.64 s | **606.4 MiB** | 35.9 KB / 115.5 KB |
| YAMNet 2 s steady 1 kHz (SHA-256 pinned) | 0.34 MiB | **57.1 ms** | — | 4 frames |

*(Note: on 600 s stereo, ~400 MiB of peak `tracemalloc` comes from `pyloudnorm`'s internal `float64` BS.1770 filter pass; the chunked STFT working set itself remains bounded below 64 MiB.)*

- Disk footprint: `backend/.venv = 266.4 MiB`, `backend/models/yamnet = 3.95 MiB`.

---

## Testing Instructions

```powershell
cd backend
.\.venv\Scripts\pytest.exe -v
```

- `tests/test_acoustic_analysis.py` — pure math/DSP unit tests (silence, DC, sine waves across 440/1000/5000 Hz, multi-tone vs white noise, impulse flux/crest, stereo correlation & per-channel DC, tiny clip & multi-sample-rate, invalid NaN/empty buffers, downsampling & latency).
- `tests/test_event_segmentation_and_yamnet.py` — temporal segmentation unit tests, mocked `FrameClassifierRuntime` adapter tests, unavailable-model path-disclosure tests, **plus** a separate real CPU YAMNet integration test (`test_real_yamnet_cpu_inference_and_label_alignment`, skipped only if `yamnet.tflite` is absent).
- `tests/test_analysis_api.py` — all 6 REST endpoints, `404`/`409`/`503` behavior, unavailable fallback warning on combined run, persistence across fresh `create_app`, cascade delete cleanup, failed-job reporting, and real YAMNet end-to-end API flow.
- `tests/test_migrations.py` — `0001 -> 0002 -> 0001 -> 0002 -> base`, existing Phase 1 data preservation across upgrade, and `compare_metadata` parity.

---

## Known Limitations

- **Moving-average smoothing trade-off:** `smoothing_window_frames=3` suppresses brief false positives but attenuates isolated 1-frame events (e.g., 0.70 drops to ~0.233); set `smoothing_window_frames=1` to keep single-frame spikes.
- **No source separation:** Event labels indicate presence in the mixture only; isolated stems are not produced.
- **Uncalibrated scores:** YAMNet sigmoid outputs are not calibrated probabilities; thresholds may need tuning per acoustic environment.
- **Single latest run per recording:** Re-running analysis replaces the stored profile/detection for that recording instead of keeping multi-version history.
- **`pyloudnorm` internal buffer:** On 10-minute stereo recordings, `pyloudnorm.Meter.integrated_loudness()` allocates its own internal `float64` copy (~400 MiB) even though STFT processing is chunked under 64 MiB.
- **In-memory submission lock:** Duplicate-job serialization uses a process-local lock, appropriate for single-process SQLite development.
