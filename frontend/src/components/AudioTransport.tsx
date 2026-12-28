import { useEffect, useRef, useState } from "react";
import type { AudioVariant } from "../types/recording";
import { getAudioUrl } from "../api/client";
import { formatDuration } from "../utils/format";

interface AudioTransportProps {
  recordingId: string;
  variant: AudioVariant;
  onVariantChange: (variant: AudioVariant) => void;
  durationHint: number;
  currentTime: number;
  onTimeUpdate: (time: number) => void;
  onDurationChange: (duration: number) => void;
  seekRequest: { time: number; seq: number } | null;
}

export function AudioTransport({
  recordingId,
  variant,
  onVariantChange,
  durationHint,
  currentTime,
  onTimeUpdate,
  onDurationChange,
  seekRequest,
}: AudioTransportProps) {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [volume, setVolume] = useState(0.9);
  const [isMuted, setIsMuted] = useState(false);
  const [playbackError, setPlaybackError] = useState<string | null>(null);

  const src = getAudioUrl(recordingId, variant);

  useEffect(() => {
    setIsPlaying(false);
    setPlaybackError(null);
    onTimeUpdate(0);
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
      audioRef.current.load();
    }
  }, [src, onTimeUpdate]);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.volume = volume;
    audio.muted = isMuted;
  }, [volume, isMuted]);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio || !seekRequest) return;
    try {
      audio.currentTime = seekRequest.time;
      onTimeUpdate(seekRequest.time);
    } catch {
      // Ignore seek before metadata is loaded
    }
  }, [seekRequest, onTimeUpdate]);

  const togglePlay = async () => {
    const audio = audioRef.current;
    if (!audio) return;
    setPlaybackError(null);
    if (audio.paused) {
      try {
        await audio.play();
        setIsPlaying(true);
      } catch (err) {
        setIsPlaying(false);
        setPlaybackError(
          err instanceof Error
            ? `Playback failed: ${err.message}`
            : "Browser could not play this audio variant."
        );
      }
    } else {
      audio.pause();
      setIsPlaying(false);
    }
  };

  const handleRestart = () => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.currentTime = 0;
    onTimeUpdate(0);
  };

  return (
    <div className="transport-bar">
      <audio
        ref={audioRef}
        src={src}
        preload="metadata"
        onTimeUpdate={(e) => onTimeUpdate(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => {
          const dur = e.currentTarget.duration;
          if (Number.isFinite(dur) && dur > 0) {
            onDurationChange(dur);
          }
        }}
        onEnded={() => setIsPlaying(false)}
        onPause={() => setIsPlaying(false)}
        onPlay={() => setIsPlaying(true)}
        onError={() =>
          setPlaybackError(
            variant === "original"
              ? "Browser cannot decode the original format directly; switch to Canonical WAV."
              : "Failed to load audio stream."
          )
        }
      />

      <div className="transport-controls">
        <button type="button" className="btn btn-transport" onClick={handleRestart} title="Jump to start">
          |&lt;
        </button>
        <button
          type="button"
          className={`btn btn-transport-primary ${isPlaying ? "is-playing" : ""}`}
          onClick={togglePlay}
        >
          {isPlaying ? "Pause" : "Play"}
        </button>
        <div className="timecode mono">
          <span className="timecode-current">{formatDuration(currentTime)}</span>
          <span className="timecode-sep">/</span>
          <span className="timecode-total">{formatDuration(durationHint)}</span>
        </div>
      </div>

      <div className="transport-right">
        <div className="segmented" role="group" aria-label="Playback audio source">
          <button
            type="button"
            className={`seg-btn ${variant === "canonical" ? "seg-active" : ""}`}
            onClick={() => onVariantChange("canonical")}
          >
            Canonical WAV
          </button>
          <button
            type="button"
            className={`seg-btn ${variant === "original" ? "seg-active" : ""}`}
            onClick={() => onVariantChange("original")}
          >
            Original
          </button>
        </div>

        <div className="volume-control">
          <button
            type="button"
            className="btn btn-ghost mono"
            onClick={() => setIsMuted((m) => !m)}
            aria-label={isMuted ? "Unmute" : "Mute"}
          >
            {isMuted || volume === 0 ? "MUTE" : "VOL"}
          </button>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={isMuted ? 0 : volume}
            onChange={(e) => {
              const v = parseFloat(e.target.value);
              setVolume(v);
              if (v > 0 && isMuted) setIsMuted(false);
            }}
            aria-label="Playback volume"
          />
        </div>
      </div>

      {playbackError && <div className="transport-error">{playbackError}</div>}
    </div>
  );
}
