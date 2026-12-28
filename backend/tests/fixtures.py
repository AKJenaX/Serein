import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path


def generate_sine_wav_bytes(
    *,
    duration_seconds: float = 1.0,
    sample_rate_hz: int = 22050,
    channels: int = 1,
    frequency_hz: float = 440.0,
    amplitude: float = 0.5,
) -> bytes:
    """Create a valid deterministic 16-bit PCM WAV byte payload in memory."""
    import io

    total_frames = int(duration_seconds * sample_rate_hz)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)

        samples = bytearray()
        for i in range(total_frames):
            t = i / sample_rate_hz
            value = math.sin(2.0 * math.pi * frequency_hz * t) * amplitude
            pcm = max(-32767, min(32767, int(round(value * 32767))))
            packed = struct.pack("<h", pcm)
            for _ in range(channels):
                samples.extend(packed)
        wf.writeframes(samples)
    return buf.getvalue()


def transcode_wav_with_ffmpeg(
    wav_bytes: bytes,
    target_path: Path,
    *,
    codec_args: list[str],
) -> bytes:
    """Encode synthetic WAV bytes into MP3/FLAC/M4A using FFmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to build compressed synthetic test fixtures.")

    src_wav = target_path.with_suffix(".src.wav")
    src_wav.write_bytes(wav_bytes)
    try:
        proc = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(src_wav), *codec_args, str(target_path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            shell=False,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg fixture transcode failed: {proc.stderr}")
        return target_path.read_bytes()
    finally:
        src_wav.unlink(missing_ok=True)


def generate_mp3_bytes(tmp_dir: Path, *, duration_seconds: float = 1.0) -> bytes:
    wav_bytes = generate_sine_wav_bytes(
        duration_seconds=duration_seconds, sample_rate_hz=44100, channels=2, frequency_hz=523.25
    )
    return transcode_wav_with_ffmpeg(
        wav_bytes,
        tmp_dir / "fixture.mp3",
        codec_args=["-c:a", "libmp3lame", "-b:a", "128k"],
    )


def generate_flac_bytes(tmp_dir: Path, *, duration_seconds: float = 1.0) -> bytes:
    wav_bytes = generate_sine_wav_bytes(
        duration_seconds=duration_seconds, sample_rate_hz=48000, channels=2, frequency_hz=330.0
    )
    return transcode_wav_with_ffmpeg(
        wav_bytes,
        tmp_dir / "fixture.flac",
        codec_args=["-c:a", "flac"],
    )


def generate_m4a_bytes(tmp_dir: Path, *, duration_seconds: float = 1.0) -> bytes:
    wav_bytes = generate_sine_wav_bytes(
        duration_seconds=duration_seconds, sample_rate_hz=44100, channels=1, frequency_hz=660.0
    )
    return transcode_wav_with_ffmpeg(
        wav_bytes,
        tmp_dir / "fixture.m4a",
        codec_args=["-c:a", "aac", "-b:a", "128k"],
    )
