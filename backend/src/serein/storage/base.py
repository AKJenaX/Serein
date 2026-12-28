from pathlib import Path
from typing import Protocol


class StorageBackend(Protocol):
    """Abstract storage interface keyed by logical forward-slash paths."""

    def resolve_path(self, key: str) -> Path:
        """Return the concrete filesystem path for a stored object key."""
        ...

    def save_file(self, key: str, source_path: Path) -> str:
        """Persist a local file under the given storage key."""
        ...

    def save_bytes(self, key: str, data: bytes) -> str:
        """Persist raw bytes under the given storage key."""
        ...

    def read_bytes(self, key: str) -> bytes:
        """Read raw bytes stored at the given key."""
        ...

    def exists(self, key: str) -> bool:
        """Return True if an object exists at the given key."""
        ...

    def get_size(self, key: str) -> int:
        """Return object size in bytes."""
        ...

    def delete(self, key: str) -> None:
        """Delete an object if it exists."""
        ...

    def delete_prefix(self, prefix: str) -> None:
        """Delete all objects and directories under a logical prefix."""
        ...
