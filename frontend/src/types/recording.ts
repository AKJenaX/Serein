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
  yamnet_available?: boolean;
  yamnet_status?: string | null;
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

export interface FeatureMeta {
  n_fft: number;
  hop_length: number;
  window: string;
  overlap_ratio: number;
  sample_rate_hz: number;
  channel_policy: string;
}

export interface FeatureSummary {
  mean: number | null;
  min: number | null;
  max: number | null;
  p90: number | null;
}

export interface AcousticFeature {
  name: string;
  unit: string;
  summary: FeatureSummary;
  timestamps_s: number[];
  values: number[];
  meta: FeatureMeta;
  downsampled: boolean;
}

export interface SilenceRegion {
  start_s: number;
  end_s: number;
  duration_seconds: number;
  mean_rms_dbfs: number | null;
}

export interface MelSpectrogramPreview {
  n_mels: number;
  frame_count: number;
  freq_min_hz: number;
  freq_max_hz: number;
  timestamps_s: number[];
  mel_frequencies_hz: number[];
  db_min: number;
  db_max: number;
  values_db: number[][];
}

export interface AcousticSummary {
  peak_amplitude: number;
  peak_dbfs: number | null;
  rms_dbfs: number | null;
  integrated_lufs: number | null;
  crest_factor_db: number | null;
  dynamic_range_db: number | null;
  dc_offset: number;
  stereo_correlation: number | null;
  silence_ratio: number;
  acoustic_complexity_index: number | null;
  spectral_entropy: number | null;
}

export interface AnalysisMetadata {
  processing_duration_ms: number;
  runtime: string;
  engine_name: string;
  engine_version: string;
  preprocessing: Record<string, unknown>;
  execution_mode: string;
  completed_at: string;
}

export interface AcousticProfile {
  recording_id: string;
  status: "ready" | "failed";
  sample_rate_hz: number;
  channels: number;
  channel_policy: string;
  duration_seconds: number;
  summary: AcousticSummary;
  frequency_distribution: Record<string, number>;
  features: Record<string, AcousticFeature>;
  silence_regions: SilenceRegion[];
  mel_spectrogram: MelSpectrogramPreview | null;
  metadata: AnalysisMetadata;
}

export interface SoundEvent {
  event_id: string;
  class_name: string;
  class_index: number;
  confidence: number;
  peak_score: number;
  mean_score: number;
  start_s: number;
  end_s: number;
  duration_seconds: number;
  frame_count: number;
  first_frame_index: number;
  last_frame_index: number;
}

export interface ClassActivitySummary {
  class_index: number;
  class_name: string;
  max_score: number;
  mean_score: number;
  event_count: number;
  total_duration_seconds: number;
}

export interface EventDetectionResult {
  recording_id: string;
  job_id?: string | null;
  model_id: string;
  model_version: string;
  prediction_granularity: "frame" | "clip";
  taxonomy: string;
  events: SoundEvent[];
  total_events: number;
  limit: number | null;
  offset: number;
  has_more: boolean;
  events_truncated: boolean;
  top_classes: ClassActivitySummary[];
  frame_count: number;
  metadata: AnalysisMetadata;
  warnings: string[];
  status: "ready" | "failed";
  disclaimer: string;
}

export interface CombinedAnalysisResponse {
  recording_id: string;
  acoustic_job: ProcessingJob;
  events_job: ProcessingJob | null;
  warnings: string[];
}

export type EnrichmentStatus = "pending" | "running" | "succeeded" | "failed" | "unavailable";
export type TemporalProfile = "continuous" | "intermittent" | "transient";
export type MeasurementScope =
  | "recording_level"
  | "time_window_mixture"
  | "model_derived"
  | "source_isolated";

export interface ComponentOccurrence {
  start_s: number;
  end_s: number;
  duration_s: number;
  confidence: number;
  source_event_ids: string[];
  first_frame_index: number | null;
  last_frame_index: number | null;
}

export interface ComponentConfidence {
  peak_score: number;
  mean_score: number;
  aggregated_score: number;
  detection_count: number;
  aggregation_method: string;
  is_calibrated_probability: false;
}

export interface AcousticCharacteristics {
  measurement_scope: MeasurementScope;
  recording_rms_dbfs: number | null;
  recording_scope: "recording_level";
  window_rms_linear: number | null;
  window_rms_dbfs: number | null;
  relative_energy_db: number | null;
  spectral_centroid_hz: number | null;
  spectral_bandwidth_hz: number | null;
  spectral_flatness: number | null;
  spectral_rolloff_hz: number | null;
  zero_crossing_rate: number | null;
  temporal_rms_variability_db: number | null;
  temporal_centroid_variability_hz: number | null;
  frequency_distribution: Record<string, number>;
  channel_policy: string;
  analyzed_frame_count: number;
  note: string;
}

export interface ComponentPrioritization {
  priority_score: number;
  factor_scores: Record<string, number>;
  factor_weights: Record<string, number>;
  factor_contributions: Record<string, number>;
  reasons: string[];
  prioritization_version: string;
  interpretation: string;
}

export interface ComponentProvenance {
  model_id: string;
  model_version: string;
  taxonomy_version: string;
  taxonomy_provenance: "explicit_audioset_521" | "unknown_fallback";
  aggregator_version: string;
  characterizer_version: string;
  prioritizer_version: string;
  separation_available: false;
  confidence_scope: "model_derived";
}

export interface AcousticComponent {
  component_id: string;
  recording_id: string;
  job_id: string | null;
  category: string;
  label: string;
  class_index: number;
  source_labels: string[];
  confidence: ComponentConfidence;
  occurrences: ComponentOccurrence[];
  recording_duration_s: number;
  occurrence_count: number;
  first_onset_s: number;
  last_offset_s: number;
  span_duration_s: number;
  active_duration_s: number;
  relative_activity: number;
  temporal_profile: TemporalProfile;
  acoustic_characteristics: AcousticCharacteristics;
  prioritization: ComponentPrioritization;
  provenance: ComponentProvenance;
}

export interface ComponentListResponse {
  job_id: string;
  recording_id: string | null;
  enrichment_status: EnrichmentStatus;
  total_components: number;
  limit: number;
  offset: number;
  has_more: boolean;
  components: AcousticComponent[];
  warnings: string[];
  error_message: string | null;
  taxonomy_version: string;
  enriched_at: string | null;
  disclaimer: string;
}
