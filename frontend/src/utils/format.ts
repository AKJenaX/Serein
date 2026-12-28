export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) {
    return "--:--";
  }
  const totalMs = Math.floor(seconds * 1000);
  const mins = Math.floor(totalMs / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const tenths = Math.floor((totalMs % 1000) / 100);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

export function formatSampleRate(hz: number | null | undefined): string {
  if (hz == null || hz <= 0) return "—";
  const khz = hz / 1000;
  return Number.isInteger(khz) ? `${khz} kHz` : `${khz.toFixed(1)} kHz`;
}

export function formatBitRate(bps: number | null | undefined): string {
  if (bps == null || bps <= 0) return "—";
  return `${Math.round(bps / 1000)} kbps`;
}

export function formatChannels(channels: number | null | undefined, layout?: string | null): string {
  if (channels == null || channels <= 0) return "—";
  const base = channels === 1 ? "Mono (1 ch)" : channels === 2 ? "Stereo (2 ch)" : `${channels} ch`;
  return layout ? `${base} · ${layout}` : base;
}

export function formatDbfs(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "-∞ dBFS";
  return `${value.toFixed(2)} dBFS`;
}

export function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function shortHash(hash: string): string {
  return hash.length > 16 ? `${hash.slice(0, 12)}…${hash.slice(-4)}` : hash;
}
