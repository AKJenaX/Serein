import type {
  ApiErrorPayload,
  AudioVariant,
  HealthResponse,
  RecordingDetail,
  RecordingListResponse,
} from "../types/recording";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly details: Record<string, unknown>;

  constructor(
    message: string,
    status: number,
    code = "API_ERROR",
    details: Record<string, unknown> = {}
  ) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

function buildUrl(path: string): string {
  return `${API_BASE}${path}`;
}

async function parseErrorResponse(response: Response): Promise<ApiError> {
  try {
    const body = (await response.json()) as Partial<ApiErrorPayload>;
    if (body?.error?.message) {
      return new ApiError(
        body.error.message,
        response.status,
        body.error.code ?? "API_ERROR",
        body.error.details ?? {}
      );
    }
  } catch {
    // Non-JSON error body
  }
  return new ApiError(`Request failed with HTTP ${response.status}.`, response.status);
}

export function getAudioUrl(recordingId: string, variant: AudioVariant): string {
  return buildUrl(`/api/v1/recordings/${encodeURIComponent(recordingId)}/audio?variant=${variant}`);
}

export async function getHealth(): Promise<HealthResponse> {
  const response = await fetch(buildUrl("/api/v1/health"));
  // Health may return 503 when degraded, still carrying a valid JSON body
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    return (await response.json()) as HealthResponse;
  }
  throw await parseErrorResponse(response);
}

export async function listRecordings(limit = 100, offset = 0): Promise<RecordingListResponse> {
  const response = await fetch(
    buildUrl(`/api/v1/recordings?limit=${encodeURIComponent(limit)}&offset=${encodeURIComponent(offset)}`)
  );
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as RecordingListResponse;
}

export async function getRecording(recordingId: string): Promise<RecordingDetail> {
  const response = await fetch(
    buildUrl(`/api/v1/recordings/${encodeURIComponent(recordingId)}`)
  );
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as RecordingDetail;
}

export async function deleteRecording(recordingId: string): Promise<void> {
  const response = await fetch(
    buildUrl(`/api/v1/recordings/${encodeURIComponent(recordingId)}`),
    { method: "DELETE" }
  );
  if (!response.ok && response.status !== 204) {
    throw await parseErrorResponse(response);
  }
}

export function uploadRecording(
  file: File,
  title: string | undefined,
  onProgress: (percent: number) => void
): Promise<RecordingDetail> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", buildUrl("/api/v1/recordings"), true);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        const pct = Math.min(99, Math.round((event.loaded / event.total) * 100));
        onProgress(pct);
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress(100);
        try {
          resolve(JSON.parse(xhr.responseText) as RecordingDetail);
        } catch {
          reject(new ApiError("Server returned an unreadable response.", xhr.status));
        }
        return;
      }

      try {
        const parsed = JSON.parse(xhr.responseText) as Partial<ApiErrorPayload>;
        if (parsed?.error?.message) {
          reject(
            new ApiError(
              parsed.error.message,
              xhr.status,
              parsed.error.code ?? "UPLOAD_ERROR",
              parsed.error.details ?? {}
            )
          );
          return;
        }
      } catch {
        // Fallback below
      }
      reject(new ApiError(`Upload failed with HTTP ${xhr.status}.`, xhr.status, "UPLOAD_ERROR"));
    };

    xhr.onerror = () => {
      reject(
        new ApiError(
          "Network error while uploading audio. Confirm the backend API is running.",
          0,
          "NETWORK_ERROR"
        )
      );
    };

    xhr.onabort = () => {
      reject(new ApiError("Upload was cancelled.", 0, "UPLOAD_CANCELLED"));
    };

    const formData = new FormData();
    formData.append("file", file);
    if (title && title.trim().length > 0) {
      formData.append("title", title.trim());
    }
    xhr.send(formData);
  });
}
