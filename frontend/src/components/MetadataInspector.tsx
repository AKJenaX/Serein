import type { RecordingDetail } from "../types/recording";
import {
  formatBitRate,
  formatBytes,
  formatChannels,
  formatDbfs,
  formatDuration,
  formatSampleRate,
  formatTimestamp,
  shortHash,
} from "../utils/format";

interface MetadataInspectorProps {
  recording: RecordingDetail;
}

function SpecRow({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="spec-row">
      <dt className="spec-label">{label}</dt>
      <dd className={`spec-value ${mono ? "mono" : ""}`}>{value}</dd>
    </div>
  );
}

export function MetadataInspector({ recording }: MetadataInspectorProps) {
  const meta = recording.metadata;
  const job = recording.latest_job;

  return (
    <div className="inspector-grid">
      <section className="panel">
        <div className="panel-header">
          <span className="panel-title">Source Audio (Preserved Original)</span>
          <span className="panel-meta mono">{recording.extension.toUpperCase()}</span>
        </div>
        <dl className="spec-list">
          <SpecRow label="Filename" value={recording.original_filename} mono />
          <SpecRow label="Container" value={meta?.format_name ?? "—"} mono />
          <SpecRow label="Codec" value={meta?.codec_name ?? "—"} mono />
          <SpecRow label="Duration" value={formatDuration(meta?.duration_seconds)} mono />
          <SpecRow label="Sample Rate" value={formatSampleRate(meta?.sample_rate_hz)} mono />
          <SpecRow
            label="Channels"
            value={formatChannels(meta?.channels, meta?.channel_layout)}
            mono
          />
          <SpecRow
            label="Bit Depth"
            value={meta?.bit_depth ? `${meta.bit_depth}-bit` : "— (lossy / container)"}
            mono
          />
          <SpecRow label="Bit Rate" value={formatBitRate(meta?.bit_rate_bps)} mono />
          <SpecRow label="File Size" value={formatBytes(recording.file_size_bytes)} mono />
          <SpecRow label="MIME Type" value={recording.mime_type} mono />
          <SpecRow label="SHA-256" value={shortHash(recording.sha256_hash)} mono />
        </dl>
      </section>

      <section className="panel">
        <div className="panel-header">
          <span className="panel-title">Canonical Working Copy & Levels</span>
          <span className="panel-meta mono">PCM S16LE</span>
        </div>
        <dl className="spec-list">
          <SpecRow label="Canonical Codec" value={meta?.canonical_codec ?? "—"} mono />
          <SpecRow
            label="Working Rate"
            value={formatSampleRate(meta?.canonical_sample_rate_hz)}
            mono
          />
          <SpecRow label="Working Channels" value={formatChannels(meta?.canonical_channels)} mono />
          <SpecRow
            label="Working Bit Depth"
            value={meta?.canonical_bit_depth ? `${meta.canonical_bit_depth}-bit` : "—"}
            mono
          />
          <SpecRow label="Canonical Size" value={formatBytes(meta?.canonical_size_bytes)} mono />
          <SpecRow label="Peak Level" value={formatDbfs(meta?.peak_dbfs)} mono />
          <SpecRow label="RMS Level" value={formatDbfs(meta?.rms_dbfs)} mono />
          <SpecRow label="Waveform Bins" value={recording.waveform ? `${recording.waveform.bin_count}` : "—"} mono />
        </dl>

        <div className="sub-divider" />

        <div className="panel-header panel-subheader">
          <span className="panel-title">Ingestion Job</span>
          <span className={`status-badge status-${job?.status ?? "queued"}`}>
            {job?.status ?? "unknown"}
          </span>
        </div>
        <dl className="spec-list">
          <SpecRow label="Job Stage" value={job?.stage ?? "—"} mono />
          <SpecRow label="Progress" value={job ? `${job.progress_pct}%` : "—"} mono />
          <SpecRow label="Ingested At" value={formatTimestamp(recording.created_at)} mono />
          <SpecRow label="Completed At" value={formatTimestamp(job?.completed_at)} mono />
          {job?.error_message && <SpecRow label="Error" value={job.error_message} />}
        </dl>
      </section>
    </div>
  );
}
