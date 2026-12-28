import { useRef, useState } from "react";
import type { ChangeEvent, DragEvent, FormEvent } from "react";
import { ApiError } from "../api/client";

const SUPPORTED_EXTENSIONS = [".wav", ".mp3", ".flac", ".m4a"];
const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;

interface UploadPanelProps {
  onUpload: (file: File, title?: string) => Promise<void>;
  isUploading: boolean;
  progressPct: number;
  uploadError: { code: string; message: string } | null;
  onClearError: () => void;
  disabled?: boolean;
}

function getExtension(filename: string): string {
  const dot = filename.lastIndexOf(".");
  return dot >= 0 ? filename.slice(dot).toLowerCase() : "";
}

export function UploadPanel({
  onUpload,
  isUploading,
  progressPct,
  uploadError,
  onClearError,
  disabled = false,
}: UploadPanelProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [localError, setLocalError] = useState<{ code: string; message: string } | null>(null);

  const activeError = localError ?? uploadError;

  const validateAndSelect = (file: File | null) => {
    onClearError();
    setLocalError(null);
    if (!file) {
      setSelectedFile(null);
      return;
    }

    const ext = getExtension(file.name);
    if (!SUPPORTED_EXTENSIONS.includes(ext)) {
      setSelectedFile(null);
      setLocalError({
        code: "UNSUPPORTED_AUDIO_FORMAT",
        message: `Unsupported extension "${ext || "(none)"}". Choose a WAV, MP3, FLAC, or M4A file.`,
      });
      return;
    }
    if (file.size === 0) {
      setSelectedFile(null);
      setLocalError({
        code: "EMPTY_FILE",
        message: "Selected file is empty (0 bytes).",
      });
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setSelectedFile(null);
      setLocalError({
        code: "FILE_TOO_LARGE",
        message: `File exceeds the ${MAX_UPLOAD_BYTES / (1024 * 1024)} MiB default limit.`,
      });
      return;
    }

    setSelectedFile(file);
    if (!title.trim()) {
      setTitle(file.name.replace(/\.[^.]+$/, ""));
    }
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    validateAndSelect(event.target.files?.[0] ?? null);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (isUploading || disabled) return;
    validateAndSelect(event.dataTransfer.files?.[0] ?? null);
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (!selectedFile || isUploading || disabled) return;
    setLocalError(null);
    try {
      await onUpload(selectedFile, title.trim() || undefined);
      setSelectedFile(null);
      setTitle("");
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    } catch (err) {
      if (!(err instanceof ApiError)) {
        setLocalError({
          code: "UPLOAD_ERROR",
          message: err instanceof Error ? err.message : "Upload failed.",
        });
      }
    }
  };

  return (
    <form className="panel upload-panel" onSubmit={handleSubmit}>
      <div className="panel-header">
        <span className="panel-title">Ingest Recording</span>
        <span className="panel-meta">WAV · MP3 · FLAC · M4A</span>
      </div>

      <div
        className={`dropzone ${isDragging ? "dropzone-active" : ""} ${selectedFile ? "dropzone-selected" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          if (!isUploading && !disabled) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => !isUploading && !disabled && fileInputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if ((e.key === "Enter" || e.key === " ") && !isUploading && !disabled) {
            e.preventDefault();
            fileInputRef.current?.click();
          }
        }}
        aria-label="Select audio file for ingestion"
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".wav,.mp3,.flac,.m4a,audio/wav,audio/mpeg,audio/flac,audio/mp4"
          onChange={handleFileChange}
          hidden
          disabled={isUploading || disabled}
        />
        {selectedFile ? (
          <>
            <div className="dropzone-filename">{selectedFile.name}</div>
            <div className="dropzone-hint mono">
              {(selectedFile.size / (1024 * 1024)).toFixed(2)} MiB · Click to replace
            </div>
          </>
        ) : (
          <>
            <div className="dropzone-prompt">Drop audio file or click to browse</div>
            <div className="dropzone-hint">Max 50 MiB · Preserved untouched + canonical PCM WAV</div>
          </>
        )}
      </div>

      <div className="form-row">
        <label className="field-label" htmlFor="recording-title">
          Title (optional)
        </label>
        <input
          id="recording-title"
          className="text-input"
          type="text"
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder="e.g. Street Traffic Morning"
          maxLength={255}
          disabled={isUploading || disabled}
        />
      </div>

      {isUploading && (
        <div className="progress-block" aria-live="polite">
          <div className="progress-label-row">
            <span>{progressPct < 99 ? "Uploading stream..." : "Probing & converting PCM WAV..."}</span>
            <span className="mono">{progressPct}%</span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${progressPct}%` }} />
          </div>
        </div>
      )}

      {activeError && (
        <div className="error-banner" role="alert">
          <div className="error-code mono">{activeError.code}</div>
          <div className="error-message">{activeError.message}</div>
        </div>
      )}

      <button
        type="submit"
        className="btn btn-primary"
        disabled={!selectedFile || isUploading || disabled}
      >
        {isUploading ? "Processing..." : "Upload & Ingest"}
      </button>
    </form>
  );
}
