import { useCallback, useEffect, useRef, useState } from "react";
import type { MouseEvent } from "react";
import type { WaveformData } from "../types/recording";
import { formatDuration } from "../utils/format";

interface WaveformViewerProps {
  waveform: WaveformData | null;
  currentTime: number;
  duration: number;
  onSeek: (timeSeconds: number) => void;
}

const RULER_HEIGHT = 22;

function computeTickStep(duration: number): number {
  if (duration <= 2) return 0.25;
  if (duration <= 5) return 0.5;
  if (duration <= 15) return 1;
  if (duration <= 30) return 2;
  if (duration <= 60) return 5;
  if (duration <= 180) return 15;
  if (duration <= 300) return 30;
  return 60;
}

export function WaveformViewer({
  waveform,
  currentTime,
  duration,
  onSeek,
}: WaveformViewerProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ width: 0, height: 184 });
  const [hoverTime, setHoverTime] = useState<number | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const effectiveDuration = duration > 0 ? duration : waveform?.duration_seconds ?? 0;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => {
      setSize({ width: el.clientWidth, height: 184 });
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || size.width <= 0) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(size.width * dpr);
    canvas.height = Math.floor(size.height * dpr);
    canvas.style.width = `${size.width}px`;
    canvas.style.height = `${size.height}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.scale(dpr, dpr);
    const width = size.width;
    const height = size.height;
    const waveTop = RULER_HEIGHT;
    const waveHeight = height - RULER_HEIGHT;
    const centerY = waveTop + waveHeight / 2;
    const halfAmp = waveHeight * 0.44;

    // Background
    ctx.fillStyle = "#0d1117";
    ctx.fillRect(0, 0, width, height);

    // Ruler background
    ctx.fillStyle = "#131922";
    ctx.fillRect(0, 0, width, RULER_HEIGHT);
    ctx.strokeStyle = "#253040";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, RULER_HEIGHT + 0.5);
    ctx.lineTo(width, RULER_HEIGHT + 0.5);
    ctx.stroke();

    // Time ruler ticks
    if (effectiveDuration > 0) {
      const step = computeTickStep(effectiveDuration);
      ctx.fillStyle = "#7c8ba1";
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
      ctx.textBaseline = "top";
      ctx.strokeStyle = "#2e3b4e";

      for (let t = 0; t <= effectiveDuration + 0.0001; t += step) {
        const x = Math.round((t / effectiveDuration) * width) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, RULER_HEIGHT - 6);
        ctx.lineTo(x, RULER_HEIGHT);
        ctx.stroke();

        // Subtle grid line
        ctx.save();
        ctx.strokeStyle = "rgba(46, 59, 78, 0.35)";
        ctx.beginPath();
        ctx.moveTo(x, RULER_HEIGHT);
        ctx.lineTo(x, height);
        ctx.stroke();
        ctx.restore();

        if (x < width - 38) {
          ctx.fillText(formatDuration(t), x + 4, 5);
        }
      }
    }

    // Center axis & ±0.5 guide lines
    ctx.strokeStyle = "#1e2734";
    ctx.beginPath();
    ctx.moveTo(0, centerY - halfAmp * 0.5 + 0.5);
    ctx.lineTo(width, centerY - halfAmp * 0.5 + 0.5);
    ctx.moveTo(0, centerY + halfAmp * 0.5 + 0.5);
    ctx.lineTo(width, centerY + halfAmp * 0.5 + 0.5);
    ctx.stroke();

    ctx.strokeStyle = "#2b3749";
    ctx.beginPath();
    ctx.moveTo(0, centerY + 0.5);
    ctx.lineTo(width, centerY + 0.5);
    ctx.stroke();

    // Waveform peaks
    if (waveform && waveform.peaks.length > 0) {
      const peaks = waveform.peaks;
      const playRatio =
        effectiveDuration > 0 ? Math.max(0, Math.min(1, currentTime / effectiveDuration)) : 0;
      const playX = playRatio * width;
      const barStep = width / peaks.length;
      const barWidth = Math.max(1, barStep * 0.72);

      for (let i = 0; i < peaks.length; i++) {
        const [minVal, maxVal] = peaks[i];
        const x = i * barStep;
        const yTop = centerY - Math.max(-1, Math.min(1, maxVal)) * halfAmp;
        const yBottom = centerY - Math.max(-1, Math.min(1, minVal)) * halfAmp;
        const rectHeight = Math.max(1.2, yBottom - yTop);

        ctx.fillStyle = x <= playX ? "#62bce8" : "#3a5a73";
        ctx.fillRect(x, yTop, barWidth, rectHeight);
      }

      // Hover cursor
      if (hoverTime !== null && effectiveDuration > 0) {
        const hx = (hoverTime / effectiveDuration) * width;
        ctx.strokeStyle = "rgba(232, 237, 245, 0.35)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hx + 0.5, waveTop);
        ctx.lineTo(hx + 0.5, height);
        ctx.stroke();
      }

      // Playhead
      ctx.strokeStyle = "#e8edf5";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(playX, 0);
      ctx.lineTo(playX, height);
      ctx.stroke();

      ctx.fillStyle = "#e8edf5";
      ctx.beginPath();
      ctx.moveTo(playX - 4, 0);
      ctx.lineTo(playX + 4, 0);
      ctx.lineTo(playX, 6);
      ctx.closePath();
      ctx.fill();
    } else {
      ctx.fillStyle = "#6c7b91";
      ctx.font = "12px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("No waveform envelope available for this recording.", width / 2, centerY);
    }
  }, [waveform, size, currentTime, effectiveDuration, hoverTime]);

  const timeFromEvent = useCallback(
    (event: MouseEvent<HTMLCanvasElement>): number | null => {
      const canvas = canvasRef.current;
      if (!canvas || effectiveDuration <= 0) return null;
      const rect = canvas.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
      return ratio * effectiveDuration;
    },
    [effectiveDuration]
  );

  return (
    <div className="waveform-block">
      <div className="waveform-header">
        <span className="section-label">Canonical Waveform Envelope</span>
        <div className="waveform-readout mono">
          {hoverTime !== null && <span>Cursor {formatDuration(hoverTime)}</span>}
          {waveform && (
            <span>
              {waveform.bin_count} bins · Peak{" "}
              {waveform.peak_dbfs != null ? `${waveform.peak_dbfs.toFixed(1)} dBFS` : "-∞"}
            </span>
          )}
        </div>
      </div>
      <div ref={containerRef} className="waveform-canvas-wrap">
        <canvas
          ref={canvasRef}
          className="waveform-canvas"
          onMouseDown={(e) => {
            const t = timeFromEvent(e);
            if (t !== null) {
              setIsDragging(true);
              onSeek(t);
            }
          }}
          onMouseMove={(e) => {
            const t = timeFromEvent(e);
            setHoverTime(t);
            if (isDragging && t !== null) {
              onSeek(t);
            }
          }}
          onMouseUp={() => setIsDragging(false)}
          onMouseLeave={() => {
            setHoverTime(null);
            setIsDragging(false);
          }}
          aria-label="Interactive audio waveform"
        />
      </div>
    </div>
  );
}
