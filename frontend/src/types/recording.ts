export type RecordingStatus = "pending" | "processing" | "ready" | "failed";
export type JobStatus = "queued" | "running" | "succeeded" | "failed";
export type AudioVariant = "canonical" | "original";

export interface ApiErrorPayload {
  error: {
    code: string;
    message: string;
    details?: Record<string, unknown>;
  };
}

export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  version: string;
  environment: string;
  database_ready: boolean;
  storage_ready: boolean;
  ffmpeg_available: boolean;
  ffprobe_available: boolean;
  ffmpeg_version: string | null;
  ffprobe_version: string | null;
}

export interface AudioMetadata {
  format_name: string;
  codec_name: string;
  duration_seconds: number;
  sample_rate_hz: number;
  channels: number;
  channel_layout: string | null;
  bit_depth: number | null;
  bit_rate_bps: number | null;
  sample_count: number | null;
  canonical_codec: string | null;
  canonical_sample_rate_hz: number | null;
  canonical_channels: number | null;
  canonical_bit_depth: number | null;
  canonical_size_bytes: number | null;
  peak_dbfs: number | null;
  rms_dbfs: number | null;
}

export interface ProcessingJob {
  id: string;
  job_type: string;
  status: JobStatus;
  stage: string;
  progress_pct: number;
  error_message: string | null;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface WaveformData {
  bin_count: number;
  duration_seconds: number;
  sample_rate_hz: number;
  channels: number;
  peak_dbfs: number | null;
  rms_dbfs: number | null;
  peaks: [number, number][];
}

export interface RecordingSummary {
  id: string;
  title: string;
  original_filename: string;
  extension: string;
  mime_type: string;
  file_size_bytes: number;
  sha256_hash: string;
  status: RecordingStatus;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  audio_url: string;
  original_audio_url: string;
  metadata: AudioMetadata | null;
  latest_job: ProcessingJob | null;
}

export interface RecordingDetail extends RecordingSummary {
  waveform: WaveformData | null;
}

export interface RecordingListResponse {
  items: RecordingSummary[];
  total: number;
  limit: number;
  offset: number;
}
