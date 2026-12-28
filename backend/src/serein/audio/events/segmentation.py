import numpy as np

from serein.domain.analysis import ClassActivitySummary, EventDetectionConfig, SoundEvent


def smooth_frame_scores(scores: np.ndarray, window_frames: int) -> np.ndarray:
    """Apply centered odd moving-average smoothing along time axis without changing shape.

    Note: Moving-average smoothing attenuates isolated single-frame spikes (e.g., a
    1-frame score of 0.70 with window=3 drops to ~0.233), which suppresses brief
    transient false positives at the cost of potentially dropping ultra-short events.
    """
    if window_frames <= 1 or scores.shape[0] <= 1:
        return scores.astype(np.float32, copy=False)

    w = min(window_frames, scores.shape[0])
    if w % 2 == 0:
        w = max(1, w - 1)
    if w <= 1:
        return scores.astype(np.float32, copy=False)

    pad = w // 2
    padded = np.pad(scores.astype(np.float32), ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(w, dtype=np.float32) / float(w)
    out = np.empty_like(scores, dtype=np.float32)
    for col in range(scores.shape[1]):
        out[:, col] = np.convolve(padded[:, col], kernel, mode="valid")
    return out


def segment_frame_predictions(
    *,
    frame_scores: np.ndarray,
    class_labels: list[str],
    hop_seconds: float,
    window_seconds: float,
    audio_duration_seconds: float,
    config: EventDetectionConfig,
) -> tuple[list[SoundEvent], list[ClassActivitySummary]]:
    """Convert multi-label frame scores (T, C) into overlapping temporal SoundEvents.

    Pipeline:
      1. Validate finite 2D score matrix (rejects NaN / +Inf / -Inf explicitly).
      2. Optional centered moving-average temporal smoothing per class.
      3. Hysteresis activation (`score >= threshold` to start, `< release_threshold` to close).
      4. Gap merging for adjacent same-class segments (`gap <= merge_gap_s`). When
         `merge_gap_s == 0.0`, non-adjacent active spans separated by an inactive frame
         are NEVER bridged even if analysis windows overlap.
      5. Minimum-duration filtering (`duration >= min_duration_s`).
      6. Segment confidence = 0.5 * peak_score + 0.5 * mean_score (uncalibrated model score).
      7. Sort chronologically and assign stable sequential `event_id` values post-sort.
    """
    if frame_scores.ndim != 2:
        raise ValueError(f"Expected 2D frame_scores (T, C), got shape {frame_scores.shape}.")
    num_frames, num_classes = frame_scores.shape
    if num_classes != len(class_labels):
        raise ValueError(
            f"Label count ({len(class_labels)}) does not match score columns ({num_classes})."
        )
    if num_frames == 0 or audio_duration_seconds <= 0.0:
        return [], []
    if not np.isfinite(frame_scores).all():
        raise ValueError(
            "frame_scores contains non-finite values (NaN, +Inf, or -Inf); refusing to segment."
        )

    release_thr = config.resolved_release_threshold
    if release_thr > config.threshold:
        raise ValueError(
            f"release_threshold ({release_thr}) must be <= threshold ({config.threshold})."
        )

    smoothed = smooth_frame_scores(frame_scores, config.smoothing_window_frames)

    max_per_class = np.max(smoothed, axis=0)
    mean_per_class = np.mean(smoothed, axis=0)
    active_classes = np.flatnonzero(max_per_class >= config.threshold)

    raw_events: list[dict[str, object]] = []
    class_event_stats: dict[int, tuple[int, float]] = {}

    for cls_idx in active_classes:
        scores_col = smoothed[:, cls_idx]
        raw_col = frame_scores[:, cls_idx]
        label = class_labels[int(cls_idx)]

        # Step 3: Hysteresis thresholding into inclusive raw frame spans [f0, f1]
        raw_spans: list[tuple[int, int]] = []
        in_event = False
        start_idx = 0
        for i in range(num_frames):
            val = float(scores_col[i])
            if not in_event:
                if val >= config.threshold:
                    in_event = True
                    start_idx = i
            else:
                if val < release_thr:
                    raw_spans.append((start_idx, i - 1))
                    in_event = False
        if in_event:
            raw_spans.append((start_idx, num_frames - 1))

        # Convert frames to clamped time spans
        time_spans: list[list[float | int]] = []
        for f0, f1 in raw_spans:
            t_start = max(0.0, f0 * hop_seconds)
            t_end = min(
                audio_duration_seconds,
                max(t_start + hop_seconds, f1 * hop_seconds + window_seconds),
            )
            if t_end <= t_start:
                continue
            time_spans.append([t_start, t_end, f0, f1])

        # Step 4: Merge adjacent segments separated by <= merge_gap_s.
        # When merge_gap_s == 0.0, never bridge across an inactive frame even if windows overlap.
        merged: list[list[float | int]] = []
        for seg in time_spans:
            if not merged:
                merged.append(seg)
                continue
            prev = merged[-1]
            prev_f1 = int(prev[3])
            curr_f0 = int(seg[2])
            gap_s = float(seg[0]) - float(prev[1])
            has_inactive_frame = curr_f0 > prev_f1 + 1
            should_merge = (
                (not has_inactive_frame and gap_s <= config.merge_gap_s)
                or (config.merge_gap_s > 0.0 and gap_s <= config.merge_gap_s)
            )
            if should_merge:
                prev[1] = max(float(prev[1]), float(seg[1]))
                prev[3] = int(seg[3])
            else:
                merged.append(seg)

        # Step 5: Minimum-duration filtering & uncalibrated confidence aggregation
        cls_count = 0
        cls_dur = 0.0
        for seg in merged:
            t_start = round(float(seg[0]), 3)
            t_end = round(float(seg[1]), 3)
            dur = round(t_end - t_start, 3)
            if dur < config.min_duration_s:
                continue
            f0 = int(seg[2])
            f1 = int(seg[3])
            seg_scores = raw_col[f0 : f1 + 1]
            peak_score = float(np.max(seg_scores))
            mean_score = float(np.mean(seg_scores))
            combined = 0.5 * peak_score + 0.5 * mean_score

            raw_events.append(
                {
                    "class_name": label,
                    "class_index": int(cls_idx),
                    "confidence": round(min(1.0, max(0.0, combined)), 4),
                    "peak_score": round(min(1.0, max(0.0, peak_score)), 4),
                    "mean_score": round(min(1.0, max(0.0, mean_score)), 4),
                    "start_s": t_start,
                    "end_s": t_end,
                    "duration_seconds": dur,
                    "frame_count": (f1 - f0 + 1),
                    "first_frame_index": f0,
                    "last_frame_index": f1,
                }
            )
            cls_count += 1
            cls_dur += dur

        if cls_count > 0:
            class_event_stats[int(cls_idx)] = (cls_count, round(cls_dur, 3))

    # Step 7: Sort chronologically, then confidence descending, then class name, and assign IDs
    raw_events.sort(
        key=lambda e: (float(e["start_s"]), -float(e["confidence"]), str(e["class_name"]))
    )
    events = [
        SoundEvent(event_id=f"evt_{idx:04d}", **item)  # type: ignore[arg-type]
        for idx, item in enumerate(raw_events, start=1)
    ]

    ranked_indices = np.argsort(-max_per_class)
    top_classes: list[ClassActivitySummary] = []
    for cls_idx in ranked_indices:
        idx = int(cls_idx)
        mx = float(max_per_class[idx])
        if mx < 0.05 and idx not in class_event_stats:
            continue
        ev_count, ev_dur = class_event_stats.get(idx, (0, 0.0))
        top_classes.append(
            ClassActivitySummary(
                class_index=idx,
                class_name=class_labels[idx],
                max_score=round(min(1.0, mx), 4),
                mean_score=round(min(1.0, float(mean_per_class[idx])), 4),
                event_count=ev_count,
                total_duration_seconds=ev_dur,
            )
        )
        if len(top_classes) >= config.top_k_classes:
            break

    return events, top_classes
