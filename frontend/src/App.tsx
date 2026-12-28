import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  deleteRecording,
  getHealth,
  getRecording,
  listRecordings,
  uploadRecording,
} from "./api/client";
import { AudioTransport } from "./components/AudioTransport";
import { MetadataInspector } from "./components/MetadataInspector";
import { RecordingSidebar } from "./components/RecordingSidebar";
import { UploadPanel } from "./components/UploadPanel";
import { WaveformViewer } from "./components/WaveformViewer";
import type {
  AudioVariant,
  HealthResponse,
  RecordingDetail,
  RecordingSummary,
} from "./types/recording";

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

  useEffect(() => {
    if (!selectedId) {
      setSelectedDetail(null);
      return;
    }

    let cancelled = false;
    setDetailLoading(true);
    setCurrentTime(0);
    setAudioDuration(0);
    setVariant("canonical");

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

    return () => {
      cancelled = true;
    };
  }, [selectedId]);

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
          <span className="brand-sub">Acoustic Ingestion Console · Phase 1</span>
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
            </>
          )}
        </section>
      </main>
    </div>
  );
}
