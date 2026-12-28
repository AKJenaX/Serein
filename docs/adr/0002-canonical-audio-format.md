# ADR 0002: Canonical Internal Audio Format

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

Uploaded environmental audio arrives in diverse containers and encodings (WAV, MP3, FLAC, M4A) with varying sample rates, bit depths, and channel layouts. We need a single canonical PCM WAV format that:
- Plays natively in all major desktop/mobile browsers via HTML5 `<audio>` (supporting Range seeking).
- Preserves acceptable disk footprint on the local workstation.
- Works cleanly with standard Python tooling without extra native libraries in Phase 1.

Browser testing and standards show `pcm_f32le` (32-bit float WAV) is **not** reliably playable inside HTML5 `<audio>` elements across Chrome, Firefox, and Safari, whereas `pcm_s16le` (16-bit integer PCM WAV) plays universally.

## Decision

1. Always preserve the original uploaded bitstream untouched (`recordings/<id>/original.<ext>`).
2. Convert every accepted upload using FFmpeg (`-xerror`) into `recordings/<id>/canonical.wav`:
   - Container: WAV (`WAVE_FORMAT_PCM`)
   - Codec: `pcm_s16le` (16-bit signed integer little-endian)
   - Sample rate: `44100 Hz` (configurable via `SEREIN_CANONICAL_SAMPLE_RATE_HZ`)
   - Channels: preserve 1 ch (mono) or 2 ch (stereo); downmix >2 ch to stereo (`SEREIN_CANONICAL_MAX_CHANNELS=2`)
3. Extract normalized `[min, max]` peak bins directly from `canonical.wav` using Python's stdlib `wave` and `array` modules in 65,536-frame chunks.

## Consequences

- Universal HTML5 playback and Range scrubbing directly from `canonical.wav` without storing a duplicate playback transcode.
- 50% smaller canonical files than 32-bit float WAV.
- Phase 2 DSP operations should promote samples to `float32` in memory during processing (and export/limit safely back to 16/24-bit PCM), or introduce an explicit float32 DSP master artifact once storage budgets expand.
