import shutil
from pathlib import Path

from serein.core.exceptions import StorageError


class LocalFilesystemStorage:
    """Local filesystem implementation of StorageBackend with path-traversal protection."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def resolve_path(self, key: str) -> Path:
        normalized = key.replace("\\", "/").lstrip("/")
        if not normalized or ".." in Path(normalized).parts:
            raise StorageError(f"Invalid storage key: {key!r}")

        candidate = (self.root_dir / normalized).resolve()
        try:
            candidate.relative_to(self.root_dir)
        except ValueError as exc:
            raise StorageError(f"Storage key escapes root directory: {key!r}") from exc
        return candidate

    def save_file(self, key: str, source_path: Path) -> str:
        dest = self.resolve_path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(source_path, dest)
        except OSError as exc:
            raise StorageError(f"Failed to store file at key {key!r}: {exc}") from exc
        return key.replace("\\", "/").lstrip("/")

    def save_bytes(self, key: str, data: bytes) -> str:
        dest = self.resolve_path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            dest.write_bytes(data)
        except OSError as exc:
            raise StorageError(f"Failed to write bytes at key {key!r}: {exc}") from exc
        return key.replace("\\", "/").lstrip("/")

    def read_bytes(self, key: str) -> bytes:
        path = self.resolve_path(key)
        if not path.is_file():
            raise StorageError(f"Stored object not found: {key!r}")
        try:
            return path.read_bytes()
        except OSError as exc:
            raise StorageError(f"Failed to read object {key!r}: {exc}") from exc

    def exists(self, key: str) -> bool:
        path = self.resolve_path(key)
        return path.is_file()

    def get_size(self, key: str) -> int:
        path = self.resolve_path(key)
        if not path.is_file():
            raise StorageError(f"Stored object not found: {key!r}")
        return path.stat().st_size

    def delete(self, key: str) -> None:
        path = self.resolve_path(key)
        if path.is_file():
            path.unlink(missing_ok=True)

    def delete_prefix(self, prefix: str) -> None:
        target = self.resolve_path(prefix)
        if target == self.root_dir:
            raise StorageError("Refusing to delete storage root directory.")
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=False)
        elif target.is_file():
            target.unlink(missing_ok=True)
