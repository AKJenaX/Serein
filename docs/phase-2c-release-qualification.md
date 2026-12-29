# SEREIN Phase 2C — Release Qualification & Adversarial Validation Report

**Mission:** Deep Engineering Mission 01 — Phase 2C Adversarial Validation, Reliability Engineering & Release Qualification  
**Target branch:** `feature/phase-2c-source-understanding`  
**Base commit:** `d5947ddca04d570317b32ef78a31ecebcca3a8b9` (`feat: add Phase 2C acoustic component intelligence engine and remediations`)  
**Verdict:** **APPROVED WITH CAVEATS** (1 MEDIUM input-validation defect `Q-H1` found and fixed with regression coverage; 0 open CRITICAL/HIGH/MEDIUM defects; 6 open LOW caveats documented)

---

## 1. Executive Summary & Release Verdict

Phase 2C (`AcousticComponent` domain model, 521-label AudioSet taxonomy, `O(N log N)` temporal aggregator, bounded-memory streaming time-window characterizer, explainable category-neutral prioritizer, Alembic `0003`, fault-isolated `ComponentService`, retrieval API, and `AcousticComponentsPanel`) was subjected to an independent adversarial qualification campaign covering Work Packages A–L.

- **One real MEDIUM defect discovered and resolved (`Q-H1`):** `GET /api/v1/analysis/jobs/{job_id}/components` accepted `start_s=Infinity` and `end_s=Infinity` with HTTP `200` because FastAPI `Query(ge=0.0)` / `Query(gt=0.0)` did not specify `allow_inf_nan=False`. Fixed in `backend/src/serein/api/routes/analysis.py` with regression assertions in `backend/tests/test_components_api_and_persistence.py`.
- **All prior remediations (`A2C-01` through `A2C-04`) held up** under adversarial testing.
- **No CRITICAL or HIGH defects found.** All failure-injection, migration-cycle, path-traversal, DSP, taxonomy, prioritization, and scaling benchmarks passed within SEREIN's stated Phase 2C scope.
- **Release verdict:** **APPROVED WITH CAVEATS** (suitable for a local Phase 2C release candidate once the user reviews and commits the `Q-H1` fix and this qualification report; no Phase 2D work started; no git commit/push/merge performed).

---

## 2. Qualification Scope & Non-Goals

Performed:
- Domain adversarial bounds, serialization, reference sweep-line invariant, and immutability audits (WP-A).
- Complete 521-label taxonomy lookup matrix (WP-B).
- Randomized reference comparison, determinism, and `N=100..250,000` scaling lab (WP-C).
- 20-signal synthetic DSP validation with independent RMS/spectral checks (WP-D).
- 600-trial prioritization randomization and 12-category neutrality verification (WP-E).
- Disposable-database Alembic migration cycling, FK, unique-constraint, and rollback checks (WP-F).
- Fault injection, cleanup-failure non-masking, single-process concurrency, delete-during-enrichment, and shared-reference guard tests (WP-G).
- API adversarial probing, SQL query-count (N+1) measurement, payload sizing, and `Q-H1` remediation (WP-H).
- Analytical frontend robustness and rendering review (WP-I).
- `60s`/`300s`/`600s` × `10`/`50`/`100`-component performance/memory benchmarks plus an experimental single-pass comparison (WP-J).
- Storage path-traversal, root-delete, and safe-delete escape checks (WP-K).
- Full backend `pytest` suite, frontend regression tests, and TypeScript/Vite production build (WP-L).

Explicitly excluded (safety constraints respected):
- No `git commit`, `git push`, `git merge`, branch switches, or history rewrites.
- No modifications to `backend/data/serein.db` or model weights.
- No new dependencies added; no jsdom/RTL installed.
- No Phase 2D implementation or neural source-separation claims.
- No multi-process SQLite stress claims (single-process SQLite scope only).

---

## 3. Baseline & Environment Inventory

| Item | Verified Value |
| :--- | :--- |
| Branch | `feature/phase-2c-source-understanding` |
| HEAD | `d5947ddca04d570317b32ef78a31ecebcca3a8b9` |
| Prior commits | `f47d65e` (Phase 2B), `1593b90` (Phase 2A), `678a455` (Phase 1) |
| Real DB (`backend/data/serein.db`) SHA-256 | `5C9DEC1886CC01F5F2307EE1EA87F9B32A4CEF0F8F9A2C68BEEBC558013BEDAB` |
| Host hardware | AMD Ryzen 7 7730U, 16 GB RAM, CPU-only (Windows 11, no CUDA) |
| Python | `3.12.12` |
| Key Python packages | NumPy `2.5.5`, SciPy `1.18.1`, Pydantic `2.14.4`, SQLAlchemy `2.1.10`, Alembic `1.20.1`, SoundFile `0.14.0`, soxr `1.2.0`, FastAPI `0.169.1` |
| Node / Frontend | Node `v22.14.0`, React `19.3.1`, TypeScript `5.9.3`, Vite `6.4.6` |
| Migrations present | `0001_phase1_baseline`, `0002_phase2b_acoustic_intelligence`, `0003_phase2c_acoustic_components` |
| Test modules | 14 backend pytest files (`backend/tests/`), 1 frontend test (`frontend/tests/eventsPage.test.mjs`) |

---

## 4. Prior Remediations Verified (`A2C-01`–`A2C-04`)

| ID | Remediation | Qualification Result |
| :--- | :--- | :--- |
| `A2C-01` | Non-finite float rejection (`allow_inf_nan=False`) on Phase 2C models | **Verified** across all Phase 2C domain models, nested dicts, and JSON tokens (`Q-H1` extended this guard to HTTP query params too). |
| `A2C-02` | Deterministic `event_id` deduplication & conflict rejection in `aggregator.py` | **Verified** — covered by randomized multi-class reference & shuffle suites plus unit tests. |
| `A2C-03` | Stale `components.json` deletion on failed enrichment | **Verified** across `char_fail`, `prio_fail`, `repo_fail`, `ser_fail`, `save_bytes_disk_full`, and `db_integrity_fail`; delete-failure non-masking logged and verified. |
| `A2C-04` | Strict `(class_index, class_name)` taxonomy resolution | **Verified** across 1,573 lookups with zero silent cross-class remaps. |

---

## 5. WP-A: Domain Model Adversarial Qualification

Target: `backend/src/serein/domain/components.py` (scratch harness `qual_wp_ae.py`, exit `0`).

- **Numeric boundaries:** `NaN`, `+Inf`, and `-Inf` rejected across all Phase 2C models and nested dicts; `-0.0`, `1e-300`, and `1e300` accepted where finite bounds permit.
- **Serialization & idempotency:** Repeated JSON round-trips are byte-identical; malformed JSON rejected; computed-field stripping does not hide unexpected keys (`extra="forbid"` rejects `evil: True`).
- **Derived-property invariants:** **500/500** randomized interval-union trials match an independent sweep-line reference.
- **Rounding observation:** `ComponentOccurrence(start_s=0.0, end_s=1e-6).duration_s` rounds to `0.0` (`round(end - start, 3)`). Benign for real audio events (`min_occurrence_duration_s >= 0.01`).
- **New LOW finding (`Q-A4`):** Pydantic `frozen=True` prevents attribute reassignment, **but nested `list`/`dict` containers** (`source_labels`, `occurrences`, `source_event_ids`, `frequency_distribution`, `factor_*`) remain Python-mutable after construction unless changed to `tuple` / read-only mappings.

---

## 6. WP-B: Taxonomy Integrity & Adversarial Lookups

Target: `backend/src/serein/domain/taxonomy.py` (version `1.0.0`).

- **1,573 deterministic adversarial lookups passed** (521 valid `(index, name)` pairs, 521 valid-index + mismatched-name pairs, 521 out-of-range-index + valid-name pairs, plus negative indices, empty/whitespace strings, casing variants, and Unicode probes).
- **Zero silent remaps** occurred.
- Note: untyped non-`str` `class_name` input raises `AttributeError`; typed API/Pydantic boundaries guard against non-string inputs.

---

## 7. WP-C: Temporal Aggregation Reference & Scale Lab

Target: `backend/src/serein/audio/components/aggregator.py` (`O(N log N)` global sort + linear sweep).

- **Correctness:** **50/50** randomized multi-class workloads matched an independent reference aggregator 100% (grouping, occurrence counts, durations, `source_event_ids`, confidence aggregation, ordering).
- **Determinism:** **20/20** randomly shuffled input trials produced identical outputs.
- **Scale benchmark (synthetic events, 50 classes, `tracemalloc` peak):**

| Events (`N`) | Wall Time (ms) | Peak Traced RAM (MB) | Output Components |
| ---: | ---: | ---: | ---: |
| `100` | `48.8` | `0.22` | `50` |
| `1,000` | `159.9` | `0.90` | `50` |
| `10,000` | `541.0` | `2.60` | `50` |
| `50,000` | `2,036.0` | `14.51` | `50` |
| `100,000` | `4,045.6` | `28.84` | `50` |
| `250,000` | `9,559.0` | `70.38` | `50` |

- **Empirical scaling ratio:** `T(100,000) / T(10,000) = 7.48x` (sub-linearithmic overhead over this range; quadratic would approach `~100x`).

---

## 8. WP-D: DSP Mathematical Validation (20 Synthetic Signals)

Target: `backend/src/serein/audio/components/characterizer.py` (2 s @ `44.1 kHz`, all outputs verified tagged `measurement_scope="time_window_mixture"`).

| Signal | Window RMS (dBFS) | Ref RMS (dBFS) | Centroid (Hz) | Flatness | ZCR | RMS Var (dB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_silence` | `None` | `None` | `None` | `None` | `0.0` | `None` |
| `02_near_sil_-130dB` | `-120.0` | `-120.0` | `1000.78` | `0.0` | `0.0453` | `0.07` |
| `03_sine_100hz` | `-9.03` | `-9.03` | `101.13` | `0.0` | `0.0045` | `0.1` |
| `04_sine_440hz` | `-9.03` | `-9.03` | `440.52` | `0.0` | `0.0199` | `0.07` |
| `05_sine_1000hz` | `-9.03` | `-9.03` | `1000.78` | `0.0` | `0.0453` | `0.07` |
| `06_sine_4000hz` | `-9.03` | `-9.03` | `4001.83` | `0.0` | `0.1812` | `0.07` |
| `07_white_noise` | `-13.98` | `-13.98` | `11020.0` | `0.5632` | `0.498` | `0.14` |
| `08_pink_noise` | `-18.75` | `-18.75` | `7240.01` | `0.1457` | `0.1734` | `1.44` |
| `09_brown_noise` | `-13.37` | `-13.37` | `1443.43` | `0.0003` | `0.0029` | `5.06` |
| `10_two_tone` | `-12.04` | `-12.04` | `1717.35` | `0.0` | `0.1287` | `0.07` |
| `11_three_tone` | `-12.22` | `-12.22` | `2418.82` | `0.0` | `0.1676` | `0.07` |
| `12_sweep_200_4000` | `-10.97` | `-10.97` | `2109.34` | `0.0` | `0.0954` | `0.07` |
| `13_am_1k_4hz` | `-13.57` | `-13.57` | `1001.06` | `0.0` | `0.0453` | `6.83` |
| `14_impulse` | `-50.37` | `-50.37` | `11025.0` | `1.0` | `0.0` | `0.0` |
| `15_periodic_imp_4hz` | `-42.36` | `-42.36` | `11025.0` | `1.0` | `0.0` | `0.0` |
| `16_burst_0.2s` | `-19.03` | `-19.03` | `1121.62` | `0.0001` | `0.0046` | `2.8` |
| `17_alternating_0.5s` | `-12.04` | `-12.04` | `1053.25` | `0.0001` | `0.0226` | `2.5` |
| `18_stereo_identical` | `-9.03` | `-9.03` | `1000.78` | `0.0` | `0.0453` | `0.07` |
| `19_stereo_antiphase` | `-9.03` | `-9.03` | `1000.78` | `0.0` | `0.0453` | `0.07` |
| `20_stereo_asym_unequal` | `-10.0` | `-10.0` | `1077.76` | `0.0` | `0.0779` | `0.07` |

Additional DSP checks:
- **Spectral ordering:** `white (0.5632) > pink (0.1457) > brown (0.0003)` flatness; centroids `11020.0 > 7240.01 > 1443.43 Hz`.
- **Anti-phase stereo:** Identical and anti-phase stereo match identically (`rms=-9.03 dBFS`, `cent=1000.78 Hz`, `flat=0.0`, `zcr=0.0453`).
- **Asymmetric unequal stereo (`0.6` @ `440 Hz`, `0.2` @ `3000 Hz`):** `low_mid=0.8999` (expected `0.90`), `high_mid=0.10` (expected `0.10`).
- **Relative energy burst over quiet background:** `9.97 dB`.
- **Pre-existing LOW (`A2C-05`) confirmed:** `-130 dBFS` near-silence clamps `window_rms_dbfs` to `-120.0` while still computing tonal descriptors (`cent=1000.78`, `flat=0.0`, `zcr=0.0453`).
- *Note:* The benign `RuntimeWarning: divide by zero encountered in power` during WP-D occurred inside the scratch harness's `colored_noise()` helper at `f=0`, not in SEREIN code.

---

## 9. WP-E: Prioritization Robustness & Category Neutrality

Target: `backend/src/serein/audio/components/prioritizer.py`.

- **600/600 randomized weight/factor trials passed** (score bounded in `[0, 1]`, effective weights sum to `1.0`, sum of contributions matches `priority_score` within `0.005`, missing `spectral_flatness` cleanly renormalizes to weight `0.0`).
- **Category neutrality verified across all 12 taxonomy categories:** identical evidence produced identical score **`0.4475`** for every category.

---

## 10. WP-F: Database, Migration & Constraint Chaos Testing

Executed strictly against disposable temporary SQLite databases (`qual_wp_fk.py`, exit `0`).

- **Repeated migration cycling (`F1`):** `upgrade head` → repeated `upgrade head` → `downgrade 0002` → `upgrade head` → `downgrade base` → repeated `downgrade base` → `upgrade head`: **PASS**.
- **Constraints & rollback (`F2`+`F3`):** Duplicate `(enrichment_id, component_id)` raises `IntegrityError` and rolls back cleanly; orphan `recording_id`/`detection_id` FK rejected with `IntegrityError`; `PRAGMA foreign_key_check` returns `[]`.

---

## 11. WP-G: Enrichment Lifecycle Chaos, Concurrency & State-Transition Matrix

Target: `backend/src/serein/services/component_service.py` (disposable DB + storage).

### Failure-Injection & Recovery Results

| Scenario | Phase 2B Status | Enrichment Status | Stale `components.json` | Host Path Leaked? | Other Recording Intact? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `char_fail` (`characterize_components_from_file`) | `succeeded` | `failed` | Deleted | No | Yes |
| `prio_fail` (`prioritize_component`) | `succeeded` | `failed` | Deleted | No | Yes |
| `repo_fail` (`ComponentRepository.replace_components`) | `succeeded` | `failed` | Deleted | No | Yes |
| `ser_fail` (`AcousticComponent.model_dump`) | `succeeded` | `failed` | Deleted | No | Yes |
| `save_bytes_disk_full` (`OSError` on `components.json`) | `succeeded` | `failed` | Deleted | No | Yes |
| `db_integrity_fail` (`IntegrityError` on write) | `succeeded` | `failed` | Deleted | No | Yes |
| `cleanup_delete_failure_non_masking` (`OSError` on delete) | `succeeded` | `failed` | Delete attempted (1×), warning logged | No | Yes |
| `delete_during_enrichment` (recording deleted mid-char) | Deleted (`204`) | Cancelled | Dir NOT recreated | N/A | Yes |
| `safe_delete_shared_ref_guard` | N/A | N/A | Retained when referenced by another detection | N/A | Yes |
| `concurrent_same_detection` (2 threads, 1 process) | `succeeded` | `['succeeded', 'succeeded']` | `enrichments=1`, `components=2` | No | Yes |

*Note on logger state in harness:* In-process programmatic Alembic `fileConfig()` (`backend/migrations/env.py`) sets `disable_existing_loggers=True` during `qual_wp_fk.py`'s earlier WP-F block (`prev_disabled=True`); the test explicitly re-enabled the logger to confirm SEREIN emits `"Failed to delete stale component artifact"`. This does not affect normal production server startup.

### State-Transition Matrix (`ComponentListResponse.enrichment_status`)

| System State | API HTTP | `enrichment_status` | Notes |
| :--- | ---: | :--- | :--- |
| Job `queued` or `running` | `200` | `pending` | Components deferred until Phase 2B commits. |
| Detection committed, enrichment started | `200` | `running` | Transient state inside `enrich_detection`. |
| Enrichment completed & committed | `200` | `succeeded` | Paginated `components` + `disclaimer`. |
| Enrichment raised non-cancellation error | `200` | `failed` | Sanitized `error_message`; Phase 2B preserved. |
| Detection exists without enrichment row | `200` | `unavailable` | Explicit warning returned. |
| Superseded / missing detection | `404` | — | `DETECTION_NOT_FOUND`. |
| Unknown `job_id` | `404` | — | `JOB_NOT_FOUND`. |
| Non-`detect_events` job | `422` | — | `INVALID_JOB_TYPE`. |

---

## 12. WP-H: API Adversarial Validation, Query Efficiency & Remediation `Q-H1`

Target: `backend/src/serein/api/routes/analysis.py` (`GET /api/v1/analysis/jobs/{job_id}/components`).

- **SQL query efficiency (no N+1):**
  - 6 components: **`4` SQL queries**, `16,063` bytes (`15.7 KiB`).
  - 50 components: **`4` SQL queries**, `129,313` bytes (`126.3 KiB`).
  - Query count is constant `O(1)` because component payloads live in `payload_json`.
- **Defect found & fixed (`Q-H1`, MEDIUM):**
  - Initial 26-probe matrix returned **2 mismatches**:
    - `start_s=Infinity` → HTTP `200` (expected `422`)
    - `end_s=Infinity` → HTTP `200` (expected `422`)
  - Root cause: `Query(default=None, ge=0.0)` and `Query(default=None, gt=0.0)` permit IEEE-754 `+Infinity` because `inf >= 0.0` and `inf > 0.0` are `True`.
  - Fix (3 lines in `backend/src/serein/api/routes/analysis.py`, lines 152–154): added `allow_inf_nan=False` to `min_confidence`, `start_s`, and `end_s`.
  - Regression test added in `backend/tests/test_components_api_and_persistence.py` (covers `min_confidence=NaN/Infinity`, `start_s=NaN/Infinity/-Infinity`, `end_s=NaN/Infinity/-Infinity`, and `start_s=1.0&end_s=1.0`).
- **Post-fix verification:** **26/26** API adversarial & traversal probes passed (bounds, SQLi string, `%`, unknown category, `NaN`/`±Infinity`, equal/inverted ranges, huge offset returning empty `200`, path-traversal `job_id` returning `404`).

---

## 13. WP-I: Frontend Robustness & Analytical Review

Method: **static/analytical source inspection** of `frontend/src/components/AcousticComponentsPanel.tsx` and `frontend/src/App.tsx` plus unit test execution of `frontend/tests/eventsPage.test.mjs` (no jsdom/RTL installed).

Verified strengths:
- `App.tsx` mounts `<AcousticComponentsPanel key={`cmp-${selectedDetail.id}`} />`, preventing stale `selectedComponentId` leakage across recording switches.
- `componentsGuardRef` reuses `createEventsPageGuard()` to discard stale/out-of-order component responses on recording switches or filter changes.
- Explicit scientific disclaimer (`time_window_mixture`, uncalibrated scores, overlapping lanes ≠ isolated sources, priority ≠ annoyance).
- Null-safe metric formatting (`!= null ? ... : "—"`), `aria-label` / `aria-pressed` / `role="alert"`, keyboard-focusable buttons, and complete state handling (`loading`, `!data`, `pending`, `running`, `failed`, `unavailable`, empty filtered results, pagination when `total_components > limit`).

LOW caveats observed:
- **`Q-I1` (LOW):** `comp.occurrences.map(...)` (timeline bars, lines 258–281) and `selected.occurrences.map(...)` (detail chips, lines 343–355) render every occurrence without a display cap or virtualization. Fine for typical recordings (`<50` occurrences/component); dense long recordings with hundreds/thousands of occurrences per component could cause DOM bloat.
- **`A2C-06` (LOW, pre-existing):** Detail panel does not visualize 7-band `frequency_distribution`, and there are no jsdom/RTL DOM tests (intentional zero-dep choice).
- **`Q-I2` (LOW, cosmetic):** `App.tsx` header subtitle still reads `"Acoustic Intelligence Console · Phase 2B"` (line 552).

---

## 14. WP-J: Performance, Memory & Single-Pass Characterization Experiment

Host: Ryzen 7 7730U (CPU-only), `44.1 kHz` stereo 16-bit PCM WAV, `tracemalloc` active (`qual_wp_j.py`, exit `0`, total wall runtime `2m53s`).

| Duration | WAV Size | Comps (Events) | Agg (ms) | Char (ms) | Prio (ms) | Ser (ms) | Peak RAM (MB) | Prio JSON (KiB) | Single-Pass Exp (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `60s` | `10.1 MB` | `10` (`30`) | `12.6` | `3,493.3` | `3.8` | `1.6` | `12.43` | `7.6` | — |
| `60s` | `10.1 MB` | `50` (`150`) | `54.3` | `18,976.4` | `18.8` | `7.9` | `12.77` | `38.2` | `17,512` (`Δrms=0.000 dB`, `Δcent=3.2 Hz`) |
| `60s` | `10.1 MB` | `100` (`300`) | `170.5` | `38,519.9` | `37.8` | `17.6` | `13.09` | `76.5` | — |
| `300s` | `50.5 MB` | `10` (`30`) | `12.7` | `11,414.4` | `3.7` | `1.6` | `12.39` | `7.7` | `10,354` (`Δrms=0.000 dB`, `Δcent=0.8 Hz`) |
| `300s` | `50.5 MB` | `50` (`150`) | `71.0` | `54,372.2` | `20.1` | `7.3` | `12.69` | `38.4` | — |
| `600s` | `100.9 MB` | `10` (`30`) | `11.6` | `12,459.4` | `5.0` | `2.5` | `12.38` | `7.7` | — |

Key engineering insight on `A2C-07`:
- **Memory is strictly flat (`12.38–13.09 MB`)** even on a `100.9 MB` (10-minute stereo) WAV.
- The experimental naive single-pass reader saved only **7.7%** at `60s/50 comps` and **9.3%** at `300s/10 comps` because **>90% of characterization runtime is per-component FFT/window computation**, not disk seeking (OS page cache serves repeated seeks cheaply).
- Slicing inside the naive single-pass harness introduced minor centroid drift (`0.8–3.2 Hz`) at `65,536`-frame file read boundaries. Production should **keep** interval-aligned seeked reads until/unless frame-aligned shared-STFT caching is designed in a future phase.

---

## 15. WP-K: Security, Path-Traversal & Information-Disclosure Guards

- `LocalFilesystemStorage.resolve_path()` rejected `../outside.json`, `recordings/../../secret`, `/../../etc/passwd`, `a\..\..\b`, and `""` with `StorageError`.
- `LocalFilesystemStorage.delete_prefix(".")` refused to delete the storage root directory (`StorageError`).
- `ComponentService._safe_delete_artifact("../outside.txt")` could not escape storage root; external sentinel file remained intact.
- Failure-injection tests confirmed zero host filesystem paths (`C:\secret\...`) leaked in API error responses or enrichment `error_message` fields.

---

## 16. WP-L: Full Regression Verification (Post-`Q-H1` Fix)

| Suite | Command | Result | Duration |
| :--- | :--- | :--- | ---: |
| Backend full suite | `backend\.venv\Scripts\pytest.exe -v` | **`87 passed, 1 warning`** | `19.27s` |
| Frontend pagination/race suite | `node --experimental-strip-types --test tests/eventsPage.test.mjs` | **`6 passed, 0 failed`** | `271.05 ms` |
| Frontend TypeScript + Vite build | `npm run build` (`tsc -b && vite build`) | **Exit `0`** (`40 modules`, CSS `17.08 kB`, JS `279.21 kB`) | `1.87s` |

*Benign warning:* `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.` (pre-existing test client dependency notice).  
*Real model test included in backend suite:* `test_real_yamnet_phase2c_components_end_to_end` ran against local `yamnet.tflite` + `yamnet_class_map.csv` on CPU and passed.

---

## 17. Findings & Risk Matrix

| ID | Severity | Status | Component | Summary |
| :--- | :--- | :--- | :--- | :--- |
| `Q-H1` | **MEDIUM** | **FIXED** | `api/routes/analysis.py` | `start_s=Infinity` and `end_s=Infinity` returned `200` instead of `422`. Fixed with `allow_inf_nan=False` + regression tests in `test_components_api_and_persistence.py`. |
| `Q-A4` | LOW | Open | `domain/components.py` | `frozen=True` blocks attribute reassignment, but nested `list`/`dict` containers remain mutable in Python callers. |
| `Q-I1` | LOW | Open | `AcousticComponentsPanel.tsx` | `occurrences.map()` has no display cap/virtualization for very dense single-component occurrence counts. |
| `Q-I2` | LOW | Open | `App.tsx` | Top-bar subtitle still says `"Phase 2B"`. |
| `A2C-05` | LOW | Open | `characterizer.py` | `-130 dBFS` near-silence clamps `window_rms_dbfs=-120.0` while still computing spectral descriptors. |
| `A2C-06` | LOW | Open | `AcousticComponentsPanel.tsx` | 7-band `frequency_distribution` omitted from detail panel; no jsdom/RTL DOM tests. |
| `A2C-07` | LOW | Open | `characterizer.py` | Repeated per-component FFT/window math dominates `50+` component latency (`38.5 s` @ `60s/100 comps`); single-pass I/O alone saves only `7.7–9.3%`. |

---

## 18. Scientific & Operational Boundaries

- **Classification ≠ source separation:** `SoundEvent` and `AcousticComponent` represent uncalibrated model evidence (`is_calibrated_probability: false`, `separation_available: false`).
- **Mixture measurements only:** All component acoustic metrics carry `measurement_scope="time_window_mixture"`; `source_isolated` is explicitly forbidden by schema validation.
- **Category-neutral prioritization:** `priority_score` measures analytical attention only, never annoyance or harm.
- **Deployment scope:** Tested strictly under **single-process SQLite** on CPU-only Windows 11. Multi-worker deployments require DB-level job locking/coordination before horizontal scaling.

---

## 19. Evidence Distinction

| Evidence Type | Where Used |
| :--- | :--- |
| **Synthetic waveforms / stubbed runtimes** | WP-A, WP-C, WP-D (20 signals), WP-E, WP-F, WP-G, WP-H, WP-J, WP-K, unit/integration pytest suites. |
| **Real YAMNet LiteRT CPU inference** | `test_real_yamnet_phase2c_components_end_to_end` (and Phase 2B YAMNet integration tests) inside the `87/87` pytest suite. |
| **Analytical/static source inspection** | WP-I frontend component robustness review (paired with Node-native `eventsPage.test.mjs` unit tests and `tsc -b && vite build`). |

---

## 20. Release Qualification Sign-Off & Integrity Verification

- **Database integrity:** `backend/data/serein.db` SHA-256 verified unchanged at `5C9DEC1886CC01F5F2307EE1EA87F9B32A4CEF0F8F9A2C68BEEBC558013BEDAB`.
- **Git constraints:** Branch remained `feature/phase-2c-source-understanding` @ `d5947ddca04d570317b32ef78a31ecebcca3a8b9`. No commits, pushes, merges, branch switches, or Phase 2D work performed.
- **Repository modifications in this mission:**
  - `backend/src/serein/api/routes/analysis.py` (`Q-H1` 3-line query validation fix)
  - `backend/tests/test_components_api_and_persistence.py` (`Q-H1` regression assertions)
  - `docs/phase-2c-release-qualification.md` (this report)
- **Final Verdict:** **APPROVED WITH CAVEATS** — ready for user review and local Phase 2C release-candidate checkpoint when authorized.
