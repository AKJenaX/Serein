from typing import Any


class SereinError(Exception):
    """Base application exception rendered into a consistent API error payload."""

    status_code: int = 500
    code: str = "INTERNAL_ERROR"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details = details or {}


class ValidationError(SereinError):
    status_code = 422
    code = "VALIDATION_ERROR"


class UnsupportedMediaError(SereinError):
    status_code = 415
    code = "UNSUPPORTED_AUDIO_FORMAT"


class PayloadTooLargeError(SereinError):
    status_code = 413
    code = "FILE_TOO_LARGE"


class CorruptedAudioError(SereinError):
    status_code = 422
    code = "CORRUPTED_AUDIO"


class NotFoundError(SereinError):
    status_code = 404
    code = "NOT_FOUND"


class ProcessingError(SereinError):
    status_code = 500
    code = "AUDIO_PROCESSING_ERROR"


class StorageError(SereinError):
    status_code = 500
    code = "STORAGE_ERROR"


class PlanValidationError(SereinError):
    status_code = 422
    code = "PLAN_VALIDATION_ERROR"


class UnsupportedActionError(SereinError):
    status_code = 422
    code = "UNSUPPORTED_ACTION"


class ModelUnavailableError(SereinError):
    status_code = 503
    code = "MODEL_UNAVAILABLE"


class AnalysisError(SereinError):
    status_code = 500
    code = "ANALYSIS_ERROR"


class TransformationError(SereinError):
    status_code = 500
    code = "TRANSFORMATION_ERROR"


class EvaluationError(SereinError):
    status_code = 500
    code = "EVALUATION_ERROR"


class ConflictError(SereinError):
    status_code = 409
    code = "CONFLICT"
