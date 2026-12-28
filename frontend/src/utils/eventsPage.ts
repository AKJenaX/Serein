export interface EventsPageToken {
  seq: number;
  recordingId: string;
}

export interface EventsPageGuard {
  beginRequest: (recordingId: string) => EventsPageToken;
  invalidate: () => void;
  isCurrent: (token: EventsPageToken, activeRecordingId: string | null) => boolean;
}

export function createEventsPageGuard(): EventsPageGuard {
  let latestSeq = 0;

  return {
    beginRequest(recordingId: string): EventsPageToken {
      latestSeq += 1;
      return { seq: latestSeq, recordingId };
    },
    invalidate(): void {
      latestSeq += 1;
    },
    isCurrent(token: EventsPageToken, activeRecordingId: string | null): boolean {
      return token.seq === latestSeq && activeRecordingId === token.recordingId;
    },
  };
}

export interface LoadEventsPageOptions<T extends { recording_id: string }> {
  guard: EventsPageGuard;
  recordingId: string;
  getCurrentRecordingId: () => string | null;
  limit: number;
  offset: number;
  fetcher: (
    recordingId: string,
    options: { limit: number; offset: number }
  ) => Promise<T | null>;
  onSuccess: (page: T) => void;
  onError: (err: unknown) => void;
}

export async function loadEventsPage<T extends { recording_id: string }>(
  opts: LoadEventsPageOptions<T>
): Promise<boolean> {
  const token = opts.guard.beginRequest(opts.recordingId);
  try {
    const page = await opts.fetcher(opts.recordingId, {
      limit: opts.limit,
      offset: opts.offset,
    });
    if (!opts.guard.isCurrent(token, opts.getCurrentRecordingId())) {
      return false;
    }
    if (!page || page.recording_id !== opts.recordingId) {
      return false;
    }
    opts.onSuccess(page);
    return true;
  } catch (err) {
    if (!opts.guard.isCurrent(token, opts.getCurrentRecordingId())) {
      return false;
    }
    opts.onError(err);
    return false;
  }
}
