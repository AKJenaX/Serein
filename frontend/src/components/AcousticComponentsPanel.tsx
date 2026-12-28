import { useMemo, useState } from "react";
import type { AcousticComponent, ComponentListResponse } from "../types/recording";
import { formatDbfs, formatDuration } from "../utils/format";

export const CATEGORY_OPTIONS: readonly { value: string; label: string }[] = [
  { value: "", label: "All categories" },
  { value: "transportation", label: "Transportation" },
  { value: "mechanical", label: "Mechanical" },
  { value: "human_activity", label: "Human Activity" },
  { value: "nature", label: "Nature" },
  { value: "weather", label: "Weather" },
  { value: "animals", label: "Animals" },
  { value: "domestic", label: "Domestic" },
  { value: "construction", label: "Construction" },
  { value: "music", label: "Music" },
  { value: "alerts_signals", label: "Alerts & Signals" },
  { value: "ambience_noise", label: "Ambience & Noise" },
  { value: "other_environmental", label: "Other Environmental" },
];

const CATEGORY_LABEL_MAP: Record<string, string> = Object.fromEntries(
  CATEGORY_OPTIONS.filter((o) => o.value).map((o) => [o.value, o.label])
);

const PROFILE_BADGE: Record<string, string> = {
  continuous: "CONT",
  intermittent: "INT",
  transient: "TRN",
};

const CAT_COLORS: Record<string, string> = {
  transportation: "#d99e4b",
  mechanical: "#b28cd9",
  human_activity: "#4fa8d5",
  nature: "#5db58a",
  weather: "#63b7b7",
  animals: "#8bc36e",
  domestic: "#c8a96e",
  construction: "#d16b6b",
  music: "#7e9de0",
  alerts_signals: "#e07a5f",
  ambience_noise: "#8a99ad",
  other_environmental: "#9b8fa6",
};

export interface ComponentFilterState {
  category: string;
  minConfidence: number;
  offset: number;
}

interface AcousticComponentsPanelProps {
  data: ComponentListResponse | null;
  loading: boolean;
  error: string | null;
  durationSeconds: number;
  currentTime: number;
  filters: ComponentFilterState;
  onFilterChange: (next: ComponentFilterState) => void;
  onSeek: (timeSeconds: number) => void;
}

export function AcousticComponentsPanel({
  data,
  loading,
  error,
  durationSeconds,
  currentTime,
  filters,
  onFilterChange,
  onSeek,
}: AcousticComponentsPanelProps) {
  const [selectedComponentId, setSelectedComponentId] = useState<string | null>(null);

  const grouped = useMemo(() => {
    if (!data) return [];
    const map = new Map<string, AcousticComponent[]>();
    for (const comp of data.components) {
      const list = map.get(comp.category) ?? [];
      list.push(comp);
      map.set(comp.category, list);
    }
    return Array.from(map.entries()).map(([category, components]) => ({
      category,
      title: CATEGORY_LABEL_MAP[category] ?? category,
      color: CAT_COLORS[category] ?? "#6b8299",
      components,
    }));
  }, [data]);

  const effectiveDuration = Math.max(0.001, durationSeconds);
  const playPct = Math.max(0, Math.min(100, (currentTime / effectiveDuration) * 100));
  const selected = data?.components.find((c) => c.component_id === selectedComponentId) ?? null;

  const pageStart = data && data.total_components > 0 ? data.offset + 1 : 0;
  const pageEnd = data ? data.offset + data.components.length : 0;
  const showPagination = Boolean(data && data.total_components > data.limit);

  const selectComp = (comp: AcousticComponent) => {
    setSelectedComponentId(comp.component_id);
    onSeek(comp.first_onset_s);
  };

  return (
    <section className="panel" aria-label="Acoustic component intelligence">
      <div className="panel-header">
        <span className="panel-title">Acoustic Components (Mixture Evidence)</span>
        <span className="panel-meta mono">
          {loading
            ? "LOADING..."
            : !data
              ? "UNAVAILABLE"
              : data.enrichment_status === "succeeded"
                ? `${data.total_components} components · v${data.taxonomy_version}`
                : data.enrichment_status.toUpperCase()}
        </span>
      </div>

      <div className="honest-note">
        Components group uncalibrated model detections sharing class identity. Acoustic metrics are{" "}
        <strong>time_window_mixture</strong> measurements of the mixed waveform — overlapping lanes do{" "}
        <strong>not</strong> represent isolated audio sources. Priority reflects analytical attention,
        not annoyance.
      </div>

      <div className="component-filter-bar mono">
        <label className="filter-control">
          <span>Category</span>
          <select
            value={filters.category}
            onChange={(e) =>
              onFilterChange({ ...filters, category: e.target.value, offset: 0 })
            }
            aria-label="Filter components by semantic category"
          >
            {CATEGORY_OPTIONS.map((opt) => (
              <option key={opt.value || "all"} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </label>
        <label className="filter-control">
          <span>Min Score</span>
          <select
            value={String(filters.minConfidence)}
            onChange={(e) =>
              onFilterChange({
                ...filters,
                minConfidence: Number(e.target.value),
                offset: 0,
              })
            }
            aria-label="Filter components by minimum model score"
          >
            <option value="0">Any</option>
            <option value="0.2">≥ 20%</option>
            <option value="0.35">≥ 35%</option>
            <option value="0.5">≥ 50%</option>
            <option value="0.7">≥ 70%</option>
          </select>
        </label>
      </div>

      {error && (
        <div className="inline-warnings" role="alert">
          {error}
        </div>
      )}

      {data?.warnings && data.warnings.length > 0 && (
        <div className="inline-warnings">
          {data.warnings.map((w, i) => (
            <div key={i}>{w}</div>
          ))}
        </div>
      )}

      {loading && !data ? (
        <div className="empty-inline">Loading acoustic components...</div>
      ) : !data ? (
        <div className="empty-inline">
          Run event detection to aggregate acoustic components, temporal profiles, and time-window
          mixture characteristics.
        </div>
      ) : data.enrichment_status === "pending" || data.enrichment_status === "running" ? (
        <div className="empty-inline">
          Component enrichment is {data.enrichment_status}. Base event detection remains accessible
          above.
        </div>
      ) : data.enrichment_status === "failed" ? (
        <div className="empty-inline" role="alert">
          Component enrichment failed ({data.error_message ?? "internal error"}). Completed Phase 2B
          event detections are preserved intact.
        </div>
      ) : data.enrichment_status === "unavailable" ? (
        <div className="empty-inline">
          Component enrichment is not available for this detection run.
        </div>
      ) : data.components.length === 0 ? (
        <div className="empty-inline">
          No acoustic components match the current filters ({data.total_components} total).
        </div>
      ) : (
        <>
          {showPagination && (
            <div className="timeline-pagination mono">
              <span>
                Showing {pageStart}–{pageEnd} of {data.total_components} components
              </span>
              <div className="pagination-controls">
                <button
                  type="button"
                  className="btn btn-inline"
                  disabled={data.offset <= 0}
                  onClick={() =>
                    onFilterChange({ ...filters, offset: Math.max(0, data.offset - data.limit) })
                  }
                >
                  Prev
                </button>
                <button
                  type="button"
                  className="btn btn-inline"
                  disabled={!data.has_more}
                  onClick={() =>
                    onFilterChange({ ...filters, offset: data.offset + data.limit })
                  }
                >
                  Next
                </button>
              </div>
            </div>
          )}

          <div className="component-groups">
            {grouped.map((group) => (
              <div key={group.category} className="component-group">
                <div className="component-group-header mono">
                  <span
                    className="legend-dot"
                    style={{ backgroundColor: group.color }}
                    aria-hidden="true"
                  />
                  <span>{group.title}</span>
                  <span className="group-count">({group.components.length})</span>
                </div>
                {group.components.map((comp) => {
                  const isSel = comp.component_id === selectedComponentId;
                  return (
                    <div
                      key={comp.component_id}
                      className={`component-row ${isSel ? "row-selected" : ""}`}
                    >
                      <button
                        type="button"
                        className="component-row-btn"
                        aria-pressed={isSel}
                        aria-label={`Select ${comp.label}, ${comp.temporal_profile}, ${comp.occurrence_count} occurrences, active ${comp.active_duration_s.toFixed(2)} seconds, priority ${(comp.prioritization.priority_score * 100).toFixed(0)} percent`}
                        onClick={() => selectComp(comp)}
                      >
                        <span className="comp-name" title={comp.label}>
                          {comp.label}
                        </span>
                        <span className="comp-meta mono">
                          <span className="profile-tag">
                            {PROFILE_BADGE[comp.temporal_profile] ?? comp.temporal_profile}
                          </span>
                          <span>{comp.occurrence_count}×</span>
                          <span>{comp.active_duration_s.toFixed(1)}s</span>
                          <span>S:{(comp.confidence.aggregated_score * 100).toFixed(0)}%</span>
                          <span>P:{(comp.prioritization.priority_score * 100).toFixed(0)}</span>
                        </span>
                      </button>

                      <div className="lane-track">
                        {comp.occurrences.map((occ, idx) => {
                          const rawLeft = (occ.start_s / effectiveDuration) * 100;
                          const leftPct = Math.max(0, Math.min(98.8, rawLeft));
                          const widthPct = Math.max(1.2, (occ.duration_s / effectiveDuration) * 100);
                          const clampedW = Math.min(100 - leftPct, widthPct);
                          return (
                            <button
                              key={`${comp.component_id}-${idx}`}
                              type="button"
                              className={`event-bar ${isSel ? "event-bar-selected" : ""}`}
                              style={{
                                left: `${leftPct}%`,
                                width: `${clampedW}%`,
                                backgroundColor: group.color,
                                opacity: 0.45 + 0.55 * occ.confidence,
                              }}
                              aria-label={`${comp.label} occurrence ${idx + 1} from ${formatDuration(occ.start_s)} to ${formatDuration(occ.end_s)}`}
                              title={`${comp.label}: ${formatDuration(occ.start_s)}–${formatDuration(occ.end_s)} (score ${(occ.confidence * 100).toFixed(0)}%)`}
                              onClick={() => {
                                setSelectedComponentId(comp.component_id);
                                onSeek(occ.start_s);
                              }}
                            />
                          );
                        })}
                        <div className="lane-playhead" style={{ left: `${playPct}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            ))}
          </div>

          {selected && (
            <div className="component-detail-panel">
              <div className="component-detail-head">
                <strong>{selected.label}</strong>
                <span className="mono detail-badges">
                  <span className="scope-badge">{selected.acoustic_characteristics.measurement_scope}</span>
                  <span className="scope-badge">{selected.provenance.confidence_scope}</span>
                  <span className="scope-badge">
                    {PROFILE_BADGE[selected.temporal_profile] ?? selected.temporal_profile} ·{" "}
                    {selected.temporal_profile}
                  </span>
                </span>
              </div>

              <div className="detail-grid mono">
                <div>
                  <div className="detail-subhead">Detection Evidence & Provenance</div>
                  <div>Model: {selected.provenance.model_id} ({selected.provenance.model_version})</div>
                  <div>Source labels: {selected.source_labels.join(", ")}</div>
                  <div>Taxonomy: {selected.category} (v{selected.provenance.taxonomy_version}, {selected.provenance.taxonomy_provenance})</div>
                  <div>
                    Score (uncalibrated): {(selected.confidence.aggregated_score * 100).toFixed(1)}%
                    (peak {(selected.confidence.peak_score * 100).toFixed(1)}% · mean{" "}
                    {(selected.confidence.mean_score * 100).toFixed(1)}% · n={selected.confidence.detection_count})
                  </div>
                  <div>Separation available: No (Phase 2C mixture analysis only)</div>
                </div>

                <div>
                  <div className="detail-subhead">Time-Window Mixture Acoustics</div>
                  <div>Window RMS: {formatDbfs(selected.acoustic_characteristics.window_rms_dbfs)} (rel {selected.acoustic_characteristics.relative_energy_db != null ? `${selected.acoustic_characteristics.relative_energy_db.toFixed(1)} dB` : "—"})</div>
                  <div>Centroid: {selected.acoustic_characteristics.spectral_centroid_hz != null ? `${selected.acoustic_characteristics.spectral_centroid_hz.toFixed(0)} Hz` : "—"} · BW: {selected.acoustic_characteristics.spectral_bandwidth_hz != null ? `${selected.acoustic_characteristics.spectral_bandwidth_hz.toFixed(0)} Hz` : "—"}</div>
                  <div>Flatness: {selected.acoustic_characteristics.spectral_flatness != null ? selected.acoustic_characteristics.spectral_flatness.toFixed(3) : "—"} · Rolloff: {selected.acoustic_characteristics.spectral_rolloff_hz != null ? `${selected.acoustic_characteristics.spectral_rolloff_hz.toFixed(0)} Hz` : "—"}</div>
                  <div>ZCR: {selected.acoustic_characteristics.zero_crossing_rate != null ? selected.acoustic_characteristics.zero_crossing_rate.toFixed(3) : "—"} · RMS Std: {selected.acoustic_characteristics.temporal_rms_variability_db != null ? `${selected.acoustic_characteristics.temporal_rms_variability_db.toFixed(1)} dB` : "—"}</div>
                  <div>Policy: {selected.acoustic_characteristics.channel_policy}</div>
                </div>

                <div>
                  <div className="detail-subhead">
                    Analytical Priority ({(selected.prioritization.priority_score * 100).toFixed(1)}/100)
                  </div>
                  {selected.prioritization.reasons.map((r, i) => (
                    <div key={i}>• {r}</div>
                  ))}
                  <div className="muted-note">{selected.prioritization.interpretation}</div>
                </div>

                <div>
                  <div className="detail-subhead">Occurrences ({selected.occurrence_count})</div>
                  <div className="occ-chips">
                    {selected.occurrences.map((occ, idx) => (
                      <button
                        key={idx}
                        type="button"
                        className="btn btn-inline mono"
                        onClick={() => onSeek(occ.start_s)}
                      >
                        {formatDuration(occ.start_s)}–{formatDuration(occ.end_s)} ({(occ.confidence * 100).toFixed(0)}%)
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
