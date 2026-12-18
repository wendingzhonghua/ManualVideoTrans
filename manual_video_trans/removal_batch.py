from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm"}


@dataclass
class RemovalBatchQueue:
    pending_paths: list[str] = field(default_factory=list)
    active: bool = False
    paused: bool = False
    cancel_requested: bool = False
    total_count: int = 0
    completed_count: int = 0
    exported_count: int = 0
    skipped_count: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)

    @property
    def current_path(self) -> str:
        return self.pending_paths[0] if self.pending_paths else ""

    def add(self, paths: list[str]) -> tuple[list[str], list[str]]:
        if self.active:
            return [], list(paths)

        existing = {path.casefold() for path in self.pending_paths}
        added: list[str] = []
        rejected: list[str] = []
        for raw_path in paths:
            path = Path(raw_path).expanduser().resolve()
            normalized = str(path)
            if (
                not path.is_file()
                or path.suffix.lower() not in VIDEO_SUFFIXES
                or normalized.casefold() in existing
            ):
                rejected.append(raw_path)
                continue
            self.pending_paths.append(normalized)
            existing.add(normalized.casefold())
            added.append(normalized)
        if added and self.paused:
            self.total_count = self.completed_count + len(self.pending_paths)
        return added, rejected

    def remove(self, path: str) -> bool:
        normalized = str(Path(path).expanduser().resolve()).casefold()
        for index, pending_path in enumerate(self.pending_paths):
            if pending_path.casefold() == normalized:
                if self.active and index == 0:
                    return False
                self.pending_paths.pop(index)
                if self.active or self.paused:
                    self.total_count = (
                        self.completed_count + len(self.pending_paths)
                    )
                    if self.paused and not self.pending_paths:
                        self.paused = False
                return True
        return False

    def start(self, *, resume: bool = False) -> bool:
        if not self.pending_paths:
            return False
        if not resume:
            self.total_count = len(self.pending_paths)
            self.completed_count = 0
            self.exported_count = 0
            self.skipped_count = 0
            self.failures.clear()
        self.active = True
        self.paused = False
        self.cancel_requested = False
        return True

    def pause(self) -> None:
        if self.active:
            self.active = False
            self.paused = True

    def request_cancel(self) -> None:
        if self.active:
            self.cancel_requested = True

    def finish_cancel(self) -> None:
        self.active = False
        self.paused = False
        self.cancel_requested = False

    def complete_current(
        self,
        outcome: str,
        error: str = "",
    ) -> str:
        if not self.active or not self.pending_paths:
            return ""
        path = self.pending_paths.pop(0)
        self.completed_count += 1
        if outcome == "exported":
            self.exported_count += 1
        elif outcome == "skipped":
            self.skipped_count += 1
        elif outcome == "failed":
            self.failures.append((path, error))
        if not self.pending_paths:
            self.active = False
        return path

    def clear(self) -> bool:
        if self.active:
            return False
        self.pending_paths.clear()
        self.paused = False
        self.cancel_requested = False
        self.total_count = 0
        self.completed_count = 0
        self.exported_count = 0
        self.skipped_count = 0
        self.failures.clear()
        return True
