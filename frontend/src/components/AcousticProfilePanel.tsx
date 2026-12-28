import { useEffect, useRef, useState } from "react";
import type { AcousticProfile, MelSpectrogramPreview } from "../types/recording";
import { formatDbfs } from "../utils/format";

interface AcousticProfilePanelProps {
  profile: AcousticProfile | null;
  currentTime: number;
  isRunning: boolean;
}

function useContainerWidth(defaultWidth = 720): [React.RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(defaultWidth);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const next = Math.max(240, Math.round(el.clientWidth || defaultWidth));
      setWidth((prev) => (prev === next ? prev : next));
    };
    update();
    if (typeof ResizeObserver === "undefined") return;
    const obs = new ResizeObserver(update);
    obs.observe(el);
    return () => obs.disconnect();
  }, [defaultWidth]);

  return [ref, width];
}

function MelCanvas({ mel, currentTime, duration }: { mel: MelSpectrogramPreview; currentTime: number; duration: number }) {
  const [wrapRef, cssWidth] = useContainerWidth(720);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || mel.frame_count <= 0 || mel.n_mels <= 0) return;

    const cssHeight = 148;
    const dpr = Math.max(1, Math.min(3, window.devicePixelRatio || 1));
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    canvas.style.width = `${cssWidth}px`;
    canvas.style.height = `${cssHeight}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#0d1117";
    ctx.fillRect(0, 0, cssWidth, cssHeight);

    const cellW = cssWidth / mel.frame_count;
    const cellH = cssHeight / mel.n_mels;
    const range = Math.max(1e-6, mel.db_max - mel.db_min);

    for (let m = 0; m < mel.n_mels; m++) {
      const row = mel.values_db[m];
      const y = cssHeight - (m + 1) * cellH;
      for (let t = 0; t < mel.frame_count; t++) {
        const norm = Math.max(0, Math.min(1, (row[t] - mel.db_min) / range));
        const r = Math.round(13 + Math.pow(norm, 2.1) * 218);
        const g = Math.round(17 + Math.pow(norm, 1.15) * 182);
        const b = Math.round(28 + Math.sin(norm * Math.PI * 0.85) * 195);
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(t * cellW, y, Math.ceil(cellW + 0.5), Math.ceil(cellH + 0.5));
      }
    }

    if (duration > 0) {
      const playX = Math.max(0, Math.min(1, currentTime / duration)) * cssWidth;
      ctx.strokeStyle = "#e8edf5";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(playX, 0);
      ctx.lineTo(playX, cssHeight);
      ctx.stroke();
    }
  }, [mel, currentTime, duration, cssWidth]);

  return (
    <div className="mel-wrap" ref={wrapRef}>
      <div className="chart-subhead mono">
        <span>Log-Mel Spectrogram ({mel.n_mels} mels · {mel.frame_count} frames)</span>
        <span>{mel.db_min.toFixed(0)} to {mel.db_max.toFixed(0)} dB</span>
      </div>
      <canvas
        ref={canvasRef}
        className="analysis-canvas"
        role="img"
        aria-label={`Log-mel spectrogram with ${mel.n_mels} mel bands across ${mel.frame_count} frames`}
      />
    </div>
  );
}

function CurvesCanvas({ profile, currentTime }: { profile: AcousticProfile; currentTime: number }) {
  const [wrapRef, cssWidth] = useContainerWidth(720);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const cssHeight = 128;
    const dpr = Math.max(1, Math.min(3, window.devicePixelRatio || 1));
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    canvas.style.width = `${cssWidth}px`;
    canvas.style.height = `${cssHeight}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#0d1117";
    ctx.fillRect(0, 0, cssWidth, cssHeight);

    const dur = Math.max(0.001, profile.duration_seconds);

    // Silence shading
    ctx.fillStyle = "rgba(212, 154, 58, 0.14)";
    for (const s of profile.silence_regions) {
      const x0 = (s.start_s / dur) * cssWidth;
      const x1 = (s.end_s / dur) * cssWidth;
      ctx.fillRect(x0, 0, Math.max(1, x1 - x0), cssHeight);
    }

    ctx.strokeStyle = "#1c2432";
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      ctx.beginPath();
      ctx.moveTo(0, frac * cssHeight);
      ctx.lineTo(cssWidth, frac * cssHeight);
      ctx.stroke();
    }

    const energy = profile.features.energy_progression;
    if (energy && energy.values.length > 1) {
      ctx.strokeStyle = "#5cb6e5";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < energy.values.length; i++) {
        const x = (energy.timestamps_s[i] / dur) * cssWidth;
        const norm = Math.max(0, Math.min(1, (energy.values[i] + 90) / 90));
        const y = cssHeight - norm * (cssHeight - 14) - 7;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    const centroid = profile.features.spectral_centroid;
    const nyquist = profile.sample_rate_hz / 2;
    if (centroid && centroid.values.length > 1) {
      ctx.strokeStyle = "#d99e4b";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      for (let i = 0; i < centroid.values.length; i++) {
        const x = (centroid.timestamps_s[i] / dur) * cssWidth;
        const norm = Math.max(0, Math.min(1, centroid.values[i] / nyquist));
        const y = cssHeight - norm * (cssHeight - 14) - 7;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    const playX = Math.max(0, Math.min(1, currentTime / dur)) * cssWidth;
    ctx.strokeStyle = "#e8edf5";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(playX, 0);
    ctx.lineTo(playX, cssHeight);
    ctx.stroke();
  }, [profile, currentTime, cssWidth]);

  return (
    <div className="mel-wrap" ref={wrapRef}>
      <div className="chart-subhead mono">
        <span>
          <span className="legend-dot dot-energy" /> Energy (dBFS) ·{" "}
          <span className="legend-dot dot-centroid" /> Spectral Centroid (Hz) ·{" "}
          <span className="legend-dot dot-silence" /> Silence Regions ({profile.silence_regions.length})
        </span>
        <span>{profile.metadata.processing_duration_ms.toFixed(0)} ms</span>
      </div>
      <canvas
        ref={canvasRef}
        className="analysis-canvas"
        role="img"
        aria-label="Energy and spectral centroid curves with silence regions"
      />
    </div>
  );
}

const BAND_LABELS: Record<string, string> = {
  sub_bass: "Sub 20–60",
  bass: "Bass 60–250",
  low_mid: "Low-Mid 250–500",
  mid: "Mid 500–2k",
  high_mid: "Hi-Mid 2k–4k",
  presence: "Presence 4k–6k",
  brilliance: "Air 6k+",
};

export function AcousticProfilePanel({ profile, currentTime, isRunning }: AcousticProfilePanelProps) {
  if (!profile) {
    return (
      <section className="panel">
        <div className="panel-header">
          <span className="panel-title">Acoustic Profile</span>
          <span className="panel-meta mono">{isRunning ? "ANALYZING..." : "NOT RUN"}</span>
        </div>
        <div className="empty-inline">
          {isRunning
            ? "Extracting frame-level acoustic features and mel spectrogram..."
            : "Run analysis to compute energy, spectral descriptors, silence regions, modulation indices, and mel spectrogram."}
        </div>
      </section>
    );
  }

  const s = profile.summary;
  return (
    <section className="panel">
      <div className="panel-header">
        <span className="panel-title">Acoustic Profile</span>
        <span className="panel-meta mono">
          {profile.metadata.engine_name} · {profile.channel_policy}
        </span>
      </div>

      <div className="kpi-strip mono">
        <div className="kpi-item">
          <span className="kpi-label">LUFS</span>
          <span className="kpi-value">{s.integrated_lufs != null ? `${s.integrated_lufs.toFixed(1)}` : "—"}</span>
        </div>
        <div className="kpi-item">
          <span className="kpi-label">Peak</span>
          <span className="kpi-value">{formatDbfs(s.peak_dbfs)}</span>
        </div>
        <div className="kpi-item">
          <span className="kpi-label">RMS</span>
          <span className="kpi-value">{formatDbfs(s.rms_dbfs)}</span>
        </div>
        <div className="kpi-item">
          <span className="kpi-label">Dyn Range</span>
          <span className="kpi-value">{s.dynamic_range_db != null ? `${s.dynamic_range_db.toFixed(1)} dB` : "—"}</span>
        </div>
        <div className="kpi-item">
          <span className="kpi-label">Silence</span>
          <span className="kpi-value">{(s.silence_ratio * 100).toFixed(1)}%</span>
        </div>
        <div className="kpi-item" title="Thresholded spectral modulation index (excludes bins < 1e-5 mean mag or < -60 dB below peak)">
          <span className="kpi-label">ACI*</span>
          <span className="kpi-value">{s.acoustic_complexity_index != null ? s.acoustic_complexity_index.toFixed(2) : "—"}</span>
        </div>
        <div className="kpi-item" title="Scale-invariant normalized Shannon spectral entropy [0..1] (flatness, not loudness)">
          <span className="kpi-label">Spec Entropy*</span>
          <span className="kpi-value">{s.spectral_entropy != null ? s.spectral_entropy.toFixed(3) : "—"}</span>
        </div>
        {profile.channels === 2 && (
          <div className="kpi-item">
            <span className="kpi-label">Stereo Corr</span>
            <span className="kpi-value">{s.stereo_correlation != null ? s.stereo_correlation.toFixed(3) : "—"}</span>
          </div>
        )}
      </div>

      <CurvesCanvas profile={profile} currentTime={currentTime} />
      {profile.mel_spectrogram && (
        <MelCanvas
          mel={profile.mel_spectrogram}
          currentTime={currentTime}
          duration={profile.duration_seconds}
        />
      )}

      <div className="band-dist">
        <div className="chart-subhead mono">
          <span>Frequency Energy Distribution (20 Hz–Nyquist)</span>
          <span>Sub-20 Hz energy unbinned</span>
        </div>
        <div className="band-rows">
          {Object.entries(profile.frequency_distribution).map(([key, share]) => (
            <div key={key} className="band-row mono">
              <span className="band-name">{BAND_LABELS[key] ?? key}</span>
              <div className="band-track">
                <div className="band-fill" style={{ width: `${Math.min(100, share * 100)}%` }} />
              </div>
              <span className="band-pct">{(share * 100).toFixed(1)}%</span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
