import { useMemo, useState } from "react";
import type { EventDetectionResult, SoundEvent } from "../types/recording";
import { formatDuration } from "../utils/format";

interface SoundEventTimelineProps {
  detection: EventDetectionResult | null;
  durationSeconds: number;
  currentTime: number;
  isRunning: boolean;
  yamnetAvailable: boolean;
  yamnetStatus?: string | null;
  onSeek: (timeSeconds: number) => void;
  onPageChange?: (offset: number) => void;
}

const LANE_COLORS = ["#4fa8d5", "#5db58a", "#d99e4b", "#b28cd9", "#d16b6b", "#63b7b7"];

export function SoundEventTimeline({
  detection,
  durationSeconds,
  currentTime,
  isRunning,
  yamnetAvailable,
  yamnetStatus,
  onSeek,
  onPageChange,
}: SoundEventTimelineProps) {
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);

  const lanes = useMemo(() => {
    if (!detection) return [];
    const grouped = new Map<string, SoundEvent[]>();
    for (const ev of detection.events) {
      const list = grouped.get(ev.class_name) ?? [];
      list.push(ev);
      grouped.set(ev.class_name, list);
    }
    return Array.from(grouped.entries()).map(([className, events], idx) => ({
      className,
      events,
      color: LANE_COLORS[idx % LANE_COLORS.length],
    }));
  }, [detection]);

  const effectiveDuration = Math.max(0.001, durationSeconds);
  const playPct = Math.max(0, Math.min(100, (currentTime / effectiveDuration) * 100));

  const selectedEvent = detection?.events.find((e) => e.event_id === selectedEventId) ?? null;
  const totalEvents = detection ? (detection.total_events ?? detection.events.length) : 0;
  const pageLimit = detection?.limit ?? Math.max(1, detection?.events.length ?? 1);
  const pageOffset = detection?.offset ?? 0;
  const pageStart = totalEvents > 0 ? pageOffset + 1 : 0;
  const pageEnd = detection ? pageOffset + detection.events.length : 0;
  const showPagination = Boolean(detection && onPageChange && totalEvents > detection.events.length);

  const selectEvent = (ev: SoundEvent) => {
    setSelectedEventId(ev.event_id);
    onSeek(ev.start_s);
  };

  return (
    <section className="panel">
      <div className="panel-header">
        <span className="panel-title">Detected Sound Events (AudioSet / YAMNet)</span>
        <span className="panel-meta mono">
          {isRunning
            ? "DETECTING..."
            : detection
              ? `${totalEvents} events · ${detection.frame_count} frames`
              : yamnetAvailable
                ? "NOT RUN"
                : "MODEL UNAVAILABLE"}
        </span>
      </div>

      <div className="honest-note">
        Classification identifies likely sound classes present in the mixed audio using uncalibrated
        AudioSet scores. It does <strong>not</strong> separate or isolate individual waveforms.
      </div>

      {!yamnetAvailable && !detection ? (
        <div className="empty-inline">
          YAMNet model is unavailable ({yamnetStatus ?? "not configured"}). Install{" "}
          <code>yamnet.tflite</code> to enable temporal event detection.
        </div>
      ) : !detection ? (
        <div className="empty-inline">
          {isRunning
            ? "Running CPU YAMNet frame inference and temporal hysteresis segmentation..."
            : "Run analysis to detect overlapping environmental sound events."}
        </div>
      ) : (
        <>
          {detection.warnings.length > 0 && (
            <div className="inline-warnings">
              {detection.warnings.map((w, i) => (
                <div key={i}>{w}</div>
              ))}
            </div>
          )}

          {detection.top_classes.length > 0 && (
            <div className="class-chip-row">
              {detection.top_classes.slice(0, 8).map((tc) => (
                <span key={tc.class_index} className="class-chip mono">
                  {tc.class_name} · max {(tc.max_score * 100).toFixed(0)}%
                </span>
              ))}
            </div>
          )}

          {showPagination && onPageChange && (
            <div className="timeline-pagination mono">
              <span>
                Showing {pageStart}–{pageEnd} of {totalEvents} events
              </span>
              <div className="pagination-controls">
                <button
                  type="button"
                  className="btn btn-inline"
                  disabled={pageOffset <= 0}
                  onClick={() => onPageChange(Math.max(0, pageOffset - pageLimit))}
                >
                  Prev
                </button>
                <button
                  type="button"
                  className="btn btn-inline"
                  disabled={!detection.has_more}
                  onClick={() => onPageChange(pageOffset + pageLimit)}
                >
                  Next
                </button>
              </div>
            </div>
          )}

          {lanes.length === 0 ? (
            <div className="empty-inline">
              No sound events crossed the activation threshold ({totalEvents} segments).
            </div>
          ) : (
            <div className="timeline-lanes" role="group" aria-label="Sound event timeline lanes">
              {lanes.map((lane) => (
                <div key={lane.className} className="timeline-lane">
                  <div className="lane-label" title={lane.className}>
                    {lane.className}
                  </div>
                  <div className="lane-track">
                    {lane.events.map((ev) => {
                      const rawLeftPct = (ev.start_s / effectiveDuration) * 100;
                      const clampedLeftPct = Math.max(0, Math.min(98.8, rawLeftPct));
                      const widthPct = Math.max(1.2, (ev.duration_seconds / effectiveDuration) * 100);
                      const clampedWidthPct = Math.min(100 - clampedLeftPct, widthPct);
                      const isSel = ev.event_id === selectedEventId;
                      const label = `${ev.class_name} from ${formatDuration(ev.start_s)} to ${formatDuration(ev.end_s)}, uncalibrated score ${(ev.confidence * 100).toFixed(0)} percent`;
                      return (
                        <button
                          key={ev.event_id}
                          type="button"
                          className={`event-bar ${isSel ? "event-bar-selected" : ""}`}
                          style={{
                            left: `${clampedLeftPct}%`,
                            width: `${clampedWidthPct}%`,
                            backgroundColor: lane.color,
                            opacity: 0.45 + 0.55 * ev.confidence,
                          }}
                          aria-label={label}
                          aria-pressed={isSel}
                          title={`${ev.class_name}: ${formatDuration(ev.start_s)}–${formatDuration(ev.end_s)} (score ${(ev.confidence * 100).toFixed(0)}%)`}
                          onClick={() => selectEvent(ev)}
                        />
                      );
                    })}
                    <div className="lane-playhead" style={{ left: `${playPct}%` }} />
                  </div>
                </div>
              ))}
            </div>
          )}

          {selectedEvent && (
            <div className="event-detail-strip mono">
              <span>Selected: {selectedEvent.class_name}</span>
              <span>
                {formatDuration(selectedEvent.start_s)} → {formatDuration(selectedEvent.end_s)} (
                {selectedEvent.duration_seconds.toFixed(2)}s)
              </span>
              <span>
                Score {(selectedEvent.confidence * 100).toFixed(1)}% (peak{" "}
                {(selectedEvent.peak_score * 100).toFixed(1)}% · mean{" "}
                {(selectedEvent.mean_score * 100).toFixed(1)}%)
              </span>
            </div>
          )}

          {detection.events.length > 0 && (
            <div className="event-table-wrap">
              <table className="event-table mono">
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Start</th>
                    <th>End</th>
                    <th>Duration</th>
                    <th>Score*</th>
                  </tr>
                </thead>
                <tbody>
                  {detection.events.map((ev) => (
                    <tr
                      key={ev.event_id}
                      tabIndex={0}
                      aria-selected={ev.event_id === selectedEventId}
                      className={ev.event_id === selectedEventId ? "row-selected" : ""}
                      onClick={() => selectEvent(ev)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          selectEvent(ev);
                        }
                      }}
                    >
                      <td className="col-class">{ev.class_name}</td>
                      <td>{formatDuration(ev.start_s)}</td>
                      <td>{formatDuration(ev.end_s)}</td>
                      <td>{ev.duration_seconds.toFixed(2)}s</td>
                      <td>{(ev.confidence * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </section>
  );
}
