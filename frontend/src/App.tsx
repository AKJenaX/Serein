import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  deleteRecording,
  getAcousticProfile,
  getAnalysisJob,
  getEventDetection,
  getHealth,
  getJobComponents,
  getRecording,
  listRecordings,
  startAcousticAnalysis,
  startCombinedAnalysis,
  startEventDetection,
  uploadRecording,
} from "./api/client";
import {
  AcousticComponentsPanel,
  type ComponentFilterState,
} from "./components/AcousticComponentsPanel";
import { AcousticProfilePanel } from "./components/AcousticProfilePanel";
import { AudioTransport } from "./components/AudioTransport";
import { MetadataInspector } from "./components/MetadataInspector";
import { RecordingSidebar } from "./components/RecordingSidebar";
import { SoundEventTimeline } from "./components/SoundEventTimeline";
import { UploadPanel } from "./components/UploadPanel";
import { WaveformViewer } from "./components/WaveformViewer";
import { createEventsPageGuard, loadEventsPage } from "./utils/eventsPage";
import type {
  AcousticProfile,
  AudioVariant,
  ComponentListResponse,
  EventDetectionResult,
  HealthResponse,
  ProcessingJob,
  RecordingDetail,
  RecordingSummary,
} from "./types/recording";

const EVENTS_PAGE_SIZE = 100;

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [recordings, setRecordings] = useState<RecordingSummary[]>([]);
  const [listLoading, setListLoading] = useState(true);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<RecordingDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [appError, setAppError] = useState<string | null>(null);

  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadError, setUploadError] = useState<{ code: string; message: string } | null>(null);

  const [variant, setVariant] = useState<AudioVariant>("canonical");
  const [currentTime, setCurrentTime] = useState(0);
  const [audioDuration, setAudioDuration] = useState(0);
  const [seekRequest, setSeekRequest] = useState<{ time: number; seq: number } | null>(null);

  const [acousticProfile, setAcousticProfile] = useState<AcousticProfile | null>(null);
  const [eventDetection, setEventDetection] = useState<EventDetectionResult | null>(null);
  const [componentsData, setComponentsData] = useState<ComponentListResponse | null>(null);
  const [componentsLoading, setComponentsLoading] = useState(false);
  const [componentsError, setComponentsError] = useState<string | null>(null);
  const [componentFilters, setComponentFilters] = useState<ComponentFilterState>({
    category: "",
    minConfidence: 0,
    offset: 0,
  });
  const [acousticJob, setAcousticJob] = useState<ProcessingJob | null>(null);
  const [eventsJob, setEventsJob] = useState<ProcessingJob | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const acousticJobRef = useRef<ProcessingJob | null>(null);
  const eventsJobRef = useRef<ProcessingJob | null>(null);
  const selectedIdRef = useRef<string | null>(selectedId);
  const eventsPageGuardRef = useRef<ReturnType<typeof createEventsPageGuard> | null>(null);
  if (eventsPageGuardRef.current === null) {
    eventsPageGuardRef.current = createEventsPageGuard();
  }
  const componentsGuardRef = useRef<ReturnType<typeof createEventsPageGuard> | null>(null);
  if (componentsGuardRef.current === null) {
    componentsGuardRef.current = createEventsPageGuard();
  }
  acousticJobRef.current = acousticJob;
  eventsJobRef.current = eventsJob;
  selectedIdRef.current = selectedId;

  const isAcousticActive =
    acousticJob?.status === "queued" || acousticJob?.status === "running";
  const isEventsActive =
    eventsJob?.status === "queued" || eventsJob?.status === "running";

  const refreshHealthAndList = useCallback(async () => {
    setListLoading(true);
    try {
      const [healthResult, listResult] = await Promise.all([
        getHealth().catch((err) => {
          setHealthError(err instanceof Error ? err.message : "Backend unreachable");
          return null;
        }),
        listRecordings().catch((err) => {
          setAppError(err instanceof Error ? err.message : "Failed to load recordings.");
          return null;
        }),
      ]);

      if (healthResult) {
        setHealth(healthResult);
        setHealthError(null);
      }
      if (listResult) {
        setRecordings(listResult.items);
        setSelectedId((prev) => {
          if (prev && listResult.items.some((item) => item.id === prev)) return prev;
          return listResult.items[0]?.id ?? null;
        });
      }
    } finally {
      setListLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealthAndList();
  }, [refreshHealthAndList]);

  const fetchComponentsForJob = useCallback(
    async (recordingId: string, jobId: string, filters: ComponentFilterState) => {
      const guard = componentsGuardRef.current;
      if (!guard) return;
      const token = guard.beginRequest(recordingId);
      setComponentsLoading(true);
      setComponentsError(null);
      try {
        const res = await getJobComponents(jobId, {
          limit: 50,
          offset: filters.offset,
          category: filters.category || undefined,
          minConfidence: filters.minConfidence,
        });
        if (!guard.isCurrent(token, selectedIdRef.current)) return;
        setComponentsData(res);
      } catch (err) {
        if (!guard.isCurrent(token, selectedIdRef.current)) return;
        setComponentsError(
          err instanceof Error ? err.message : "Failed to load acoustic components."
        );
      } finally {
        if (guard.isCurrent(token, selectedIdRef.current)) {
          setComponentsLoading(false);
        }
      }
    },
    []
  );

  useEffect(() => {
    eventsPageGuardRef.current?.invalidate();
    componentsGuardRef.current?.invalidate();
    if (!selectedId) {
      setSelectedDetail(null);
      setAcousticProfile(null);
      setEventDetection(null);
      setComponentsData(null);
      setComponentsLoading(false);
      setComponentsError(null);
      setComponentFilters({ category: "", minConfidence: 0, offset: 0 });
      setAcousticJob(null);
      setEventsJob(null);
      setAnalysisError(null);
      return;
    }

    let cancelled = false;
    setDetailLoading(true);
    setCurrentTime(0);
    setAudioDuration(0);
    setVariant("canonical");
    setAcousticProfile(null);
    setEventDetection(null);
    setComponentsData(null);
    setComponentsLoading(false);
    setComponentsError(null);
    const defaultFilters: ComponentFilterState = { category: "", minConfidence: 0, offset: 0 };
    setComponentFilters(defaultFilters);
    setAcousticJob(null);
    setEventsJob(null);
    setAnalysisError(null);

    getRecording(selectedId)
      .then((detail) => {
        if (!cancelled) {
          setSelectedDetail(detail);
          setAudioDuration(detail.metadata?.duration_seconds ?? 0);
          setAppError(null);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setAppError(err instanceof Error ? err.message : "Failed to load recording details.");
        }
      })
      .finally(() => {
        if (!cancelled) setDetailLoading(false);
      });

    getAcousticProfile(selectedId)
      .then((profile) => {
        if (!cancelled) setAcousticProfile(profile);
      })
      .catch((err) => {
        if (!cancelled && (!(err instanceof ApiError) || err.status !== 404)) {
          setAnalysisError(err instanceof Error ? err.message : "Failed to load acoustic profile.");
        }
      });

    getEventDetection(selectedId, { limit: EVENTS_PAGE_SIZE, offset: 0 })
      .then((detection) => {
        if (!cancelled) {
          setEventDetection(detection);
          if (detection?.job_id) {
            void fetchComponentsForJob(selectedId, detection.job_id, defaultFilters);
          }
        }
      })
      .catch((err) => {
        if (!cancelled && (!(err instanceof ApiError) || err.status !== 404)) {
          setAnalysisError(err instanceof Error ? err.message : "Failed to load sound events.");
        }
      });

    return () => {
      cancelled = true;
      eventsPageGuardRef.current?.invalidate();
      componentsGuardRef.current?.invalidate();
    };
  }, [selectedId, fetchComponentsForJob]);

  useEffect(() => {
    if (!selectedId || (!isAcousticActive && !isEventsActive)) {
      return;
    }

    let cancelled = false;
    const recordingIdAtPoll = selectedId;

    const timer = window.setInterval(() => {
      const curAc = acousticJobRef.current;
      if (curAc && (curAc.status === "queued" || curAc.status === "running")) {
        void getAnalysisJob(curAc.id)
          .then((job) => {
            if (cancelled) return;
            setAcousticJob(job);
            if (job.status === "succeeded") {
              void getAcousticProfile(recordingIdAtPoll)
                .then((profile) => {
                  if (!cancelled) setAcousticProfile(profile);
                })
                .catch((err) => {
                  if (!cancelled) {
                    setAnalysisError(
                      err instanceof Error ? err.message : "Failed to load completed acoustic profile."
                    );
                  }
                });
            } else if (job.status === "failed") {
              setAnalysisError(job.error_message ?? "Acoustic analysis job failed.");
            }
          })
          .catch((err) => {
            if (!cancelled) {
              setAcousticJob(null);
              setAnalysisError(
                err instanceof Error ? err.message : "Failed to poll acoustic analysis job."
              );
            }
          });
      }

      const curEv = eventsJobRef.current;
      if (curEv && (curEv.status === "queued" || curEv.status === "running")) {
        void getAnalysisJob(curEv.id)
          .then((job) => {
            if (cancelled) return;
            setEventsJob(job);
            if (job.status === "succeeded") {
              void getEventDetection(recordingIdAtPoll, { limit: EVENTS_PAGE_SIZE, offset: 0 })
                .then((detection) => {
                  if (!cancelled) {
                    setEventDetection(detection);
                    const nextFilters: ComponentFilterState = {
                      category: "",
                      minConfidence: 0,
                      offset: 0,
                    };
                    setComponentFilters(nextFilters);
                    void fetchComponentsForJob(
                      recordingIdAtPoll,
                      detection?.job_id ?? job.id,
                      nextFilters
                    );
                  }
                })
                .catch((err) => {
                  if (!cancelled) {
                    setAnalysisError(
                      err instanceof Error ? err.message : "Failed to load completed sound events."
                    );
                  }
                });
            } else if (job.status === "failed") {
              setAnalysisError(job.error_message ?? "Sound-event detection job failed.");
            }
          })
          .catch((err) => {
            if (!cancelled) {
              setEventsJob(null);
              setAnalysisError(
                err instanceof Error ? err.message : "Failed to poll sound-event detection job."
              );
            }
          });
      }
    }, 650);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [selectedId, isAcousticActive, isEventsActive, fetchComponentsForJob]);

  const handleComponentFilterChange = useCallback(
    (next: ComponentFilterState) => {
      setComponentFilters(next);
      const jobId = eventDetection?.job_id ?? eventsJobRef.current?.id;
      if (selectedId && jobId) {
        void fetchComponentsForJob(selectedId, jobId, next);
      }
    },
    [selectedId, eventDetection?.job_id, fetchComponentsForJob]
  );

  const handleEventsPageChange = useCallback(
    async (nextOffset: number) => {
      const guard = eventsPageGuardRef.current;
      if (!selectedId || !guard) return;
      await loadEventsPage({
        guard,
        recordingId: selectedId,
        getCurrentRecordingId: () => selectedIdRef.current,
        limit: EVENTS_PAGE_SIZE,
        offset: nextOffset,
        fetcher: getEventDetection,
        onSuccess: setEventDetection,
        onError: (err) => {
          setAnalysisError(err instanceof Error ? err.message : "Failed to load sound-event page.");
        },
      });
    },
    [selectedId]
  );

  const handleRunCombined = async () => {
    if (!selectedId) return;
    setAnalysisError(null);
    try {
      const res = await startCombinedAnalysis(selectedId);
      setAcousticJob(res.acoustic_job);
      if (res.events_job) {
        setEventsJob(res.events_job);
      }
      if (res.warnings.length > 0) {
        setAnalysisError(res.warnings.join(" "));
      }
    } catch (err) {
      setAnalysisError(err instanceof Error ? err.message : "Failed to start full analysis.");
    }
  };

  const handleRunAcoustic = async () => {
    if (!selectedId) return;
    setAnalysisError(null);
    try {
      const job = await startAcousticAnalysis(selectedId);
      setAcousticJob(job);
    } catch (err) {
      setAnalysisError(err instanceof Error ? err.message : "Failed to start acoustic profiling.");
    }
  };

  const handleRunEvents = async () => {
    if (!selectedId) return;
    setAnalysisError(null);
    try {
      const job = await startEventDetection(selectedId);
      setEventsJob(job);
    } catch (err) {
      setAnalysisError(err instanceof Error ? err.message : "Failed to start event detection.");
    }
  };

  const handleUpload = async (file: File, title?: string) => {
    setIsUploading(true);
    setUploadProgress(0);
    setUploadError(null);
    setAppError(null);

    try {
      const created = await uploadRecording(file, title, setUploadProgress);
      setRecordings((prev) => [created, ...prev.filter((r) => r.id !== created.id)]);
      setSelectedId(created.id);
      setSelectedDetail(created);
      setAudioDuration(created.metadata?.duration_seconds ?? 0);
      setVariant("canonical");
    } catch (err) {
      if (err instanceof ApiError) {
        setUploadError({ code: err.code, message: err.message });
      } else {
        setUploadError({
          code: "UPLOAD_ERROR",
          message: err instanceof Error ? err.message : "Upload failed.",
        });
      }
      throw err;
    } finally {
      setIsUploading(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await deleteRecording(id);
      setRecordings((prev) => {
        const next = prev.filter((item) => item.id !== id);
        if (selectedId === id) {
          setSelectedId(next[0]?.id ?? null);
          setAcousticProfile(null);
          setEventDetection(null);
          setComponentsData(null);
          setComponentsError(null);
          setAcousticJob(null);
          setEventsJob(null);
          setAnalysisError(null);
          if (next.length === 0) setSelectedDetail(null);
        }
        return next;
      });
    } catch (err) {
      setAppError(err instanceof Error ? err.message : "Failed to delete recording.");
    }
  };

  const handleSeek = useCallback((timeSeconds: number) => {
    setSeekRequest((prev) => ({ time: timeSeconds, seq: (prev?.seq ?? 0) + 1 }));
  }, []);

  const backendReady = health?.status === "ok";
  const ffmpegMissing = health !== null && (!health.ffmpeg_available || !health.ffprobe_available);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <span className="brand-name">SEREIN</span>
          <span className="brand-sub">Acoustic Intelligence Console · Phase 2B</span>
        </div>

        <div className="health-strip mono">
          {healthError ? (
            <span className="health-pill health-bad">API OFFLINE</span>
          ) : health ? (
            <>
              <span className={`health-pill ${backendReady ? "health-ok" : "health-warn"}`}>
                API {health.status.toUpperCase()}
              </span>
              <span
                className={`health-pill ${
                  health.ffmpeg_available && health.ffprobe_available ? "health-ok" : "health-bad"
                }`}
              >
                FFMPEG {health.ffmpeg_available ? "OK" : "MISSING"}
              </span>
              <span
                className={`health-pill ${health.yamnet_available ? "health-ok" : "health-warn"}`}
                title={health.yamnet_status ?? undefined}
              >
                YAMNET {health.yamnet_available ? "READY" : "UNAVAILABLE"}
              </span>
            </>
          ) : (
            <span className="health-pill">CHECKING...</span>
          )}
        </div>
      </header>

      {ffmpegMissing && (
        <div className="global-banner banner-warn">
          FFmpeg or FFprobe was not detected on the backend host. Install FFmpeg and ensure it is on
          PATH before uploading audio.
        </div>
      )}

      {appError && (
        <div className="global-banner banner-error" role="alert">
          <span>{appError}</span>
          <button type="button" className="btn-inline" onClick={() => setAppError(null)}>
            Dismiss
          </button>
        </div>
      )}

      <main className="workspace">
        <aside className="sidebar">
          <UploadPanel
            onUpload={handleUpload}
            isUploading={isUploading}
            progressPct={uploadProgress}
            uploadError={uploadError}
            onClearError={() => setUploadError(null)}
            disabled={ffmpegMissing}
          />
          <RecordingSidebar
            recordings={recordings}
            selectedId={selectedId}
            onSelect={setSelectedId}
            onDelete={handleDelete}
            isLoading={listLoading}
          />
        </aside>

        <section className="stage">
          {detailLoading && !selectedDetail ? (
            <div className="panel empty-stage">Loading recording details...</div>
          ) : !selectedDetail ? (
            <div className="panel empty-stage">
              <h1 className="empty-title">No Recording Selected</h1>
              <p className="empty-desc">
                Upload a WAV, MP3, FLAC, or M4A environmental recording on the left to extract
                container metadata, preserve the original bitstream, transcode to a canonical 16-bit
                44.1 kHz PCM WAV master, and inspect the waveform envelope.
              </p>
            </div>
          ) : (
            <>
              <div className="panel stage-header">
                <div>
                  <h1 className="recording-title">{selectedDetail.title}</h1>
                  <div className="recording-subtitle mono">
                    <span>{selectedDetail.original_filename}</span>
                    <span>·</span>
                    <span>ID {selectedDetail.id}</span>
                  </div>
                </div>
                <span className={`status-badge status-${selectedDetail.status}`}>
                  {selectedDetail.status}
                </span>
              </div>

              <div className="panel player-panel">
                <WaveformViewer
                  waveform={selectedDetail.waveform}
                  currentTime={currentTime}
                  duration={audioDuration || selectedDetail.metadata?.duration_seconds || 0}
                  onSeek={handleSeek}
                />
                <AudioTransport
                  recordingId={selectedDetail.id}
                  variant={variant}
                  onVariantChange={setVariant}
                  durationHint={audioDuration || selectedDetail.metadata?.duration_seconds || 0}
                  currentTime={currentTime}
                  onTimeUpdate={setCurrentTime}
                  onDurationChange={setAudioDuration}
                  seekRequest={seekRequest}
                />
              </div>

              <MetadataInspector recording={selectedDetail} />

              <div className="panel analysis-toolbar">
                <div className="analysis-toolbar-left">
                  <span className="panel-title">Acoustic Intelligence</span>
                  {(acousticJob?.status === "queued" || acousticJob?.status === "running") && (
                    <span className="job-pill mono">
                      Acoustic: {acousticJob.stage} ({acousticJob.progress_pct}%)
                    </span>
                  )}
                  {(eventsJob?.status === "queued" || eventsJob?.status === "running") && (
                    <span className="job-pill mono">
                      Events: {eventsJob.stage} ({eventsJob.progress_pct}%)
                    </span>
                  )}
                </div>
                <div className="analysis-toolbar-actions">
                  <button
                    type="button"
                    className="btn"
                    onClick={() => void handleRunAcoustic()}
                    disabled={acousticJob?.status === "queued" || acousticJob?.status === "running"}
                  >
                    Profile Only
                  </button>
                  <button
                    type="button"
                    className="btn"
                    onClick={() => void handleRunEvents()}
                    disabled={
                      !health?.yamnet_available ||
                      eventsJob?.status === "queued" ||
                      eventsJob?.status === "running"
                    }
                  >
                    Events Only
                  </button>
                  <button
                    type="button"
                    className="btn btn-accent"
                    onClick={() => void handleRunCombined()}
                    disabled={
                      acousticJob?.status === "queued" ||
                      acousticJob?.status === "running" ||
                      eventsJob?.status === "queued" ||
                      eventsJob?.status === "running"
                    }
                  >
                    Run Full Analysis
                  </button>
                </div>
              </div>

              {analysisError && (
                <div className="panel analysis-error" role="alert">
                  <span>{analysisError}</span>
                  <button type="button" className="btn-inline" onClick={() => setAnalysisError(null)}>
                    Dismiss
                  </button>
                </div>
              )}

              <AcousticComponentsPanel
                key={`cmp-${selectedDetail.id}`}
                data={componentsData}
                loading={componentsLoading}
                error={componentsError}
                durationSeconds={audioDuration || selectedDetail.metadata?.duration_seconds || 0}
                currentTime={currentTime}
                filters={componentFilters}
                onFilterChange={handleComponentFilterChange}
                onSeek={handleSeek}
              />

              <SoundEventTimeline
                key={selectedDetail.id}
                detection={eventDetection}
                durationSeconds={audioDuration || selectedDetail.metadata?.duration_seconds || 0}
                currentTime={currentTime}
                isRunning={isEventsActive}
                yamnetAvailable={Boolean(health?.yamnet_available)}
                yamnetStatus={health?.yamnet_status}
                onSeek={handleSeek}
                onPageChange={(nextOffset) => void handleEventsPageChange(nextOffset)}
              />

              <AcousticProfilePanel
                profile={acousticProfile}
                currentTime={currentTime}
                isRunning={acousticJob?.status === "queued" || acousticJob?.status === "running"}
              />
            </>
          )}
        </section>
      </main>
    </div>
  );
}
