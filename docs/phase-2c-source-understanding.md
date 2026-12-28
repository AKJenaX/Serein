# SEREIN Phase 2C — Acoustic Component Intelligence Engine

Phase 2C transforms Phase 2B's segmented `SoundEvent` detections into temporally structured, semantically grouped, acoustically characterized, and explainably prioritized `AcousticComponent` representations.

> **Core scientific distinction:**
> 1. **`SoundEvent`** — an individual model-derived temporal detection segment.
> 2. **`AcousticComponent`** — an aggregation of related detections sharing original model class identity.
> 3. **`SeparatedSource`** — a future independently estimated audio waveform (**not** implemented in Phase 2C).
>
> All component acoustic measurements are **`time_window_mixture`** measurements computed over unioned active occurrence intervals of the **mixed** canonical waveform. Overlapping sources contribute to every metric. All confidence scores are **uncalibrated model outputs** (`is_calibrated_probability: false`), never calibrated probabilities or source-separation confidence.

---

## Pipeline Overview

```text
Phase 2B SoundEventRecord rows (committed first)
   │
   ▼  (fault-isolated enrichment boundary inside ComponentService)
aggregate_events_to_components()   [O(N log N), identity = (class_index, class_name)]
   │  ├─ Deterministic 521-label taxonomy mapping (v1.0.0, unknown -> other_environmental)
   │  ├─ Occurrence consolidation (<= merge_gap_s, preserving ALL source_event_ids)
   │  └─ Temporal profile classification (continuous | intermittent | transient)
   ▼
characterize_components_from_file() [streaming seeked soundfile reads, zero full-file copy]
   │  ├─ Multichannel anti-phase-safe RMS/dBFS/relative energy vs recording
   │  ├─ Incoherent stereo-averaged power spectrum (centroid, bandwidth, flatness, rolloff)
   │  ├─ Channel-averaged ZCR & temporal RMS/centroid variability
   │  └─ 7-band power distribution (20 Hz–Nyquist; undefined metrics stay None)
   ▼
prioritize_component()              [explainable analytical attention score, category-neutral]
   │
   ▼
component_enrichments + acoustic_components tables (Alembic 0003) + components.json
```

---

## Sound Taxonomy (`domain/taxonomy.py`, v1.0.0)

- Explicitly maps **all 521** AudioSet/YAMNet labels verified index-for-index against `backend/models/yamnet/yamnet_class_map.csv` (`0` diffs).
- 12 stable category identifiers:
  `transportation` (39), `mechanical` (37), `human_activity` (67), `nature` (17), `weather` (6), `animals` (64), `domestic` (42), `construction` (9), `music` (144), `alerts_signals` (27), `ambience_noise` (18), `other_environmental` (51).
- Preserves original `class_index` and `class_name`. Unknown or mismatched future labels deterministically fall back to `other_environmental` with `provenance="unknown_fallback"`.
- Semantic grouping organizes human inspection and filtering; it does **not** prove physical source identity.

---

## Temporal Aggregation (`audio/components/aggregator.py`, v1.0.0)

- Reuses Phase 2B's tested smoothing/hysteresis segmentation output (`list[SoundEvent]`) without rerunning YAMNet.
- Groups strictly by `(class_index, class_name)` so distinct labels in the same category (e.g., `Car`, `Truck`, `Motorcycle`) remain separate components.
- Single global sort + linear sweep (`O(N log N)`).
- Consolidates intervals separated by `<= merge_gap_s` (`0.5 s` default) while retaining **all** `source_event_ids` and frame bounds.
- Deterministic temporal profiles (configurable in `ComponentAggregationConfig`):
  - `continuous`: `relative_activity >= 0.70` AND `span_ratio >= 0.60`.
  - `intermittent`: `occurrence_count >= 2` (or active duration `> transient_max_duration_s`).
  - `transient`: single occurrence with `active_duration_s <= 1.5 s`.
- Post-sort stable IDs (`cmp_0001`, ...).

---

## Time-Window Acoustic Characterization (`audio/components/characterizer.py`, v1.0.0)

- Streams `canonical.wav` directly using `soundfile.SoundFile.seek()` over unioned occurrence intervals (`65,536`-frame read cap). Peak memory stays smaller than the WAV itself.
- Reuses Phase 2B DSP conventions (`FREQ_BANDS`, `_to_dbfs`, multichannel RMS, incoherent stereo-averaged power spectra, channel-averaged ZCR).
- Computes: `window_rms_linear`, `window_rms_dbfs`, `relative_energy_db` (vs `recording_level` RMS), `spectral_centroid_hz`, `spectral_bandwidth_hz`, `spectral_flatness` (geometric/arithmetic mean of power spectrum), `spectral_rolloff_hz` (85%), `zero_crossing_rate`, `temporal_rms_variability_db`, `temporal_centroid_variability_hz`, and 7-band `frequency_distribution`.
- Digital silence returns `None` for undefined spectral/dB metrics (never misleading zeros).
- Domain validator **explicitly forbids** `measurement_scope="source_isolated"` in Phase 2C.

---

## Explainable Prioritization (`audio/components/prioritizer.py`, v1.0.0)

Analytical attention score in `[0, 1]` over 6 configurable, normalized factors:

| Factor | Default Weight | Definition |
| :--- | ---: | :--- |
| `model_confidence` | `0.25` | Aggregated uncalibrated model score (`0.5 * peak + 0.5 * mean`) |
| `relative_activity` | `0.20` | Union active duration / recording duration |
| `temporal_persistence` | `0.20` | `(last_offset_s - first_onset_s) / recording_duration_s` |
| `continuity` | `0.15` | `continuous=1.0`, `intermittent=0.55`, `transient=0.25` |
| `repetition` | `0.10` | `min(1.0, (occurrence_count - 1) / 4.0)` |
| `spectral_concentration` | `0.10` | `1.0 - spectral_flatness` (renormalized out when undefined) |

No loudness=annoyance assumption and zero category bias (`Car` and `Bird` with identical evidence receive identical scores).

---

## Persistence & Fault Isolation

- Additive Alembic migration `0003_phase2c_acoustic_components` (revises `0002_phase2b_acoustic_intelligence`):
  - `component_enrichments`: 1:1 with `event_detections`, tracks explicit lifecycle (`pending` | `running` | `succeeded` | `failed` | `unavailable`), engine versions, `artifact_storage_key`, warnings, and sanitized error message.
  - `acoustic_components`: indexed on `enrichment_id`, `detection_id`, `recording_id`, `job_id`, `category`, `first_onset_s`, `priority_score`, with `UniqueConstraint("enrichment_id", "component_id")`.
  - Occurrences and nested metric objects are stored in `payload_json` because they are always fetched with their parent component, avoiding N+1 joins while keeping atomic replacement simple.
- Writes deterministic `recordings/<id>/analysis/components.json` alongside `events.json`.
- **Fault isolation:** `ComponentService.enrich_detection()` executes strictly **after** Phase 2B `SoundEventDetectionRecord` commits. Any non-cancellation error sets `enrichment_status="failed"` with a sanitized message and preserves completed Phase 2B events intact.

---

## API Contract

### `GET /api/v1/analysis/jobs/{job_id}/components`

Query params:
- `limit` (`1..200`, default `50`)
- `offset` (`>= 0`, default `0`)
- `category` (validated against the 12 stable category IDs)
- `min_confidence` (`0.0..1.0`)
- `start_s` (`>= 0.0`), `end_s` (`> 0.0`, must satisfy `end_s > start_s`)

Ordering: `priority_score DESC, first_onset_s ASC, component_id ASC`.

Explicit behaviors:
- Missing job → `404 JOB_NOT_FOUND`
- Non-`detect_events` job → `422 INVALID_JOB_TYPE`
- Running/queued job → `200` with `enrichment_status="pending"`
- Superseded/missing detection → `404 DETECTION_NOT_FOUND`
- Failed enrichment → `200` with `enrichment_status="failed"`, sanitized `error_message`, empty `components`
- Valid enrichment → `200` with paginated `components` and `disclaimer`

Backward compatibility: existing event endpoints remain intact; `EventDetectionResult` adds only optional `job_id: str | None = None`.

---

## Performance Observations (Ryzen 7 7730U, CPU-only, Windows 11)

60 s stereo `44.1 kHz` WAV (`20.2 MiB`), 50 synthetic events across 10 overlapping classes:

| Metric | Value |
| :--- | ---: |
| Aggregation (`aggregate_events_to_components`) | **25.30 ms** |
| Streaming characterization (`characterize_components_from_file`) | **3,915.56 ms** |
| Total enrichment (incl. prioritization) | **3,946.58 ms** |
| Peak `tracemalloc` memory | **12.45 MiB** (`0.6×` file size) |
| Generated components | **10** |

---

## Known Limitations & Future Source-Separation Integration

- **No source isolation yet:** Phase 2C characterizes mixture time windows only. When neural source separation (e.g., SAM Audio / AudioSep via remote GPU) is integrated behind `SourceSeparationEngine`, each `AcousticComponent` can attach an optional `separated_audio_ref: AudioRef` and produce genuinely `source_isolated` measurements in a separate versioned schema.
- **Latest-run-only retention:** Re-running event detection supersedes the prior `job_id` detection (`404 DETECTION_NOT_FOUND` for the old job).
- **Repeated overlapping window reads:** A recording with many heavily overlapping components seeks/reads overlapping intervals once per component (fast and bounded in RAM at `12.45 MiB` for 10 components on 60 s stereo; a future pass could batch intervals in one single-pass sweep for 100+ dense components).
- **Single-process SQLite scope:** Multi-worker concurrency requires DB-level job locking.
