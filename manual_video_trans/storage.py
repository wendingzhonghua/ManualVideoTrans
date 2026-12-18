import base64
import ctypes
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from PySide6.QtCore import QStandardPaths

from .models import Project


def app_data_dir() -> Path:
    root = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
    root.mkdir(parents=True, exist_ok=True)
    return root


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.c_ulong),
        ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
    ]


def _dpapi_transform(value: bytes, protect: bool) -> bytes:
    if os.name != "nt":
        raise OSError("密钥加密功能仅支持 Windows DPAPI。")

    source = ctypes.create_string_buffer(value)
    input_blob = _DataBlob(
        len(value),
        ctypes.cast(source, ctypes.POINTER(ctypes.c_ubyte)),
    )
    output_blob = _DataBlob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    if protect:
        transform = crypt32.CryptProtectData
        transform.argtypes = [
            ctypes.POINTER(_DataBlob),
            ctypes.c_wchar_p,
            ctypes.POINTER(_DataBlob),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(_DataBlob),
        ]
        success = transform(
            ctypes.byref(input_blob),
            "ManualVideoTrans credential",
            None,
            None,
            None,
            0,
            ctypes.byref(output_blob),
        )
    else:
        transform = crypt32.CryptUnprotectData
        transform.argtypes = [
            ctypes.POINTER(_DataBlob),
            ctypes.c_void_p,
            ctypes.POINTER(_DataBlob),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(_DataBlob),
        ]
        success = transform(
            ctypes.byref(input_blob),
            None,
            None,
            None,
            None,
            0,
            ctypes.byref(output_blob),
        )
    transform.restype = ctypes.c_int
    if not success:
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        return ctypes.string_at(output_blob.pbData, output_blob.cbData)
    finally:
        kernel32.LocalFree(output_blob.pbData)


class AppConfig:
    """JSON-backed application settings with Windows-protected API secrets."""

    def __init__(self) -> None:
        self.path = app_data_dir() / "config.json"
        self.data: dict = {}
        if self.path.is_file():
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self.data = loaded

    def value(self, key: str, default=None):
        if "/" in key:
            section, name = key.split("/", 1)
            return self.data.get(section, {}).get(name, default)
        return self.data.get(key, default)

    def setValue(self, key: str, value) -> None:
        if "/" in key:
            section, name = key.split("/", 1)
            self.data.setdefault(section, {})[name] = value
        else:
            self.data[key] = value
        self.sync()

    def secret(self, name: str) -> str:
        stored = self.data.get("secrets", {}).get(name, "")
        if not stored:
            return ""
        if not stored.startswith("dpapi:v1:"):
            return ""
        encrypted = base64.b64decode(stored.removeprefix("dpapi:v1:"))
        return _dpapi_transform(encrypted, protect=False).decode("utf-8")

    def set_secret(self, name: str, value: str) -> None:
        secrets = self.data.setdefault("secrets", {})
        if value:
            encrypted = _dpapi_transform(value.encode("utf-8"), protect=True)
            secrets[name] = "dpapi:v1:" + base64.b64encode(encrypted).decode("ascii")
        else:
            secrets.pop(name, None)
        self.sync()

    def sync(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_suffix(".json.tmp")
        temp_path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp_path.replace(self.path)


class LocalStore:
    def __init__(self) -> None:
        self.path = app_data_dir() / "manual_video_trans.sqlite3"
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS glossary (
                    source TEXT NOT NULL,
                    normalized_source TEXT NOT NULL UNIQUE,
                    translation TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS translation_cache (
                    provider TEXT NOT NULL,
                    source TEXT NOT NULL,
                    translation TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (provider, source)
                )
                """
            )

    @staticmethod
    def normalize(source: str) -> str:
        return " ".join(source.strip().casefold().split())

    def lookup_term(self, source: str) -> str | None:
        key = self.normalize(source)
        if not key:
            return None
        with self._connect() as db:
            row = db.execute(
                "SELECT translation FROM glossary WHERE normalized_source = ?",
                (key,),
            ).fetchone()
        return None if row is None else str(row["translation"])

    def add_term(self, source: str, translation: str) -> bool:
        source = source.strip()
        translation = translation.strip()
        key = self.normalize(source)
        if not key or not translation:
            return False
        with self._connect() as db:
            cursor = db.execute(
                """
                INSERT OR IGNORE INTO glossary(source, normalized_source, translation)
                VALUES (?, ?, ?)
                """,
                (source, key, translation),
            )
            if cursor.rowcount > 0:
                db.execute("DELETE FROM translation_cache")
        return cursor.rowcount > 0

    def update_term(self, old_source: str, source: str, translation: str) -> None:
        old_key = self.normalize(old_source)
        source = source.strip()
        translation = translation.strip()
        key = self.normalize(source)
        if not key or not translation:
            raise ValueError("原文和译文不能为空")
        with self._connect() as db:
            db.execute(
                """
                UPDATE glossary
                SET source = ?, normalized_source = ?, translation = ?
                WHERE normalized_source = ?
                """,
                (source, key, translation, old_key),
            )
            db.execute("DELETE FROM translation_cache")

    def delete_term(self, source: str) -> None:
        with self._connect() as db:
            db.execute(
                "DELETE FROM glossary WHERE normalized_source = ?",
                (self.normalize(source),),
            )
            db.execute("DELETE FROM translation_cache")

    def all_terms(self) -> list[tuple[str, str]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT source, translation FROM glossary ORDER BY source COLLATE NOCASE"
            ).fetchall()
        return [(str(row["source"]), str(row["translation"])) for row in rows]

    def replace_terms(self, terms: list[tuple[str, str]]) -> None:
        prepared = []
        seen: set[str] = set()
        for source, translation in terms:
            source, translation = source.strip(), translation.strip()
            normalized = self.normalize(source)
            if not normalized or not translation:
                continue
            if normalized in seen:
                raise ValueError(f"术语原文重复：{source}")
            seen.add(normalized)
            prepared.append((source, normalized, translation))
        with self._connect() as db:
            db.execute("DELETE FROM glossary")
            db.executemany(
                """
                INSERT INTO glossary(source, normalized_source, translation)
                VALUES (?, ?, ?)
                """,
                prepared,
            )
            db.execute("DELETE FROM translation_cache")

    def cached_translation(self, provider: str, source: str) -> str | None:
        with self._connect() as db:
            row = db.execute(
                """
                SELECT translation FROM translation_cache
                WHERE provider = ? AND source = ?
                """,
                (provider, source),
            ).fetchone()
        return None if row is None else str(row["translation"])

    def cache_translation(self, provider: str, source: str, translation: str) -> None:
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO translation_cache(provider, source, translation)
                VALUES (?, ?, ?)
                ON CONFLICT(provider, source) DO UPDATE SET
                    translation = excluded.translation,
                    created_at = CURRENT_TIMESTAMP
                """,
                (provider, source, translation),
            )


def save_project(path: str, project: Project) -> None:
    target = Path(path)
    target.write_text(
        json.dumps(project.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_project(path: str) -> Project:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Project.from_dict(data)
