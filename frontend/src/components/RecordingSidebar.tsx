import { useState } from "react";
import type { RecordingSummary } from "../types/recording";
import { formatDuration, formatSampleRate } from "../utils/format";

interface RecordingSidebarProps {
  recordings: RecordingSummary[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onDelete: (id: string) => Promise<void>;
  isLoading: boolean;
}

export function RecordingSidebar({
  recordings,
  selectedId,
  onSelect,
  onDelete,
  isLoading,
}: RecordingSidebarProps) {
  const [confirmId, setConfirmId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const handleConfirmDelete = async (id: string) => {
    setDeletingId(id);
    try {
      await onDelete(id);
    } finally {
      setDeletingId(null);
      setConfirmId(null);
    }
  };

  return (
    <section className="panel library-panel">
      <div className="panel-header">
        <span className="panel-title">Recordings</span>
        <span className="panel-meta mono">{recordings.length}</span>
      </div>

      {isLoading && recordings.length === 0 ? (
        <div className="empty-inline">Loading recordings...</div>
      ) : recordings.length === 0 ? (
        <div className="empty-inline">No recordings ingested yet.</div>
      ) : (
        <ul className="recording-list">
          {recordings.map((rec) => {
            const isActive = rec.id === selectedId;
            return (
              <li
                key={rec.id}
                className={`recording-item ${isActive ? "recording-item-active" : ""}`}
              >
                <button
                  type="button"
                  className="recording-select-btn"
                  onClick={() => onSelect(rec.id)}
                >
                  <div className="recording-item-top">
                    <span className="recording-item-title">{rec.title}</span>
                    <span className={`status-dot status-${rec.status}`} title={rec.status} />
                  </div>
                  <div className="recording-item-meta mono">
                    <span>{rec.extension.replace(".", "").toUpperCase()}</span>
                    <span>{formatDuration(rec.metadata?.duration_seconds)}</span>
                    <span>{formatSampleRate(rec.metadata?.sample_rate_hz)}</span>
                  </div>
                </button>

                {confirmId === rec.id ? (
                  <div className="delete-confirm">
                    <button
                      type="button"
                      className="btn-inline btn-danger"
                      disabled={deletingId === rec.id}
                      onClick={() => void handleConfirmDelete(rec.id)}
                    >
                      {deletingId === rec.id ? "..." : "Delete"}
                    </button>
                    <button
                      type="button"
                      className="btn-inline"
                      disabled={deletingId === rec.id}
                      onClick={() => setConfirmId(null)}
                    >
                      Cancel
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    className="recording-delete-btn"
                    title="Delete recording"
                    aria-label={`Delete ${rec.title}`}
                    onClick={() => setConfirmId(rec.id)}
                  >
                    ×
                  </button>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
