"""Image store: PNG files on disk plus a SQLite index of metadata.

Layout under the store root::

    images/2026/12/15/<id>.png
    index.sqlite3

Every record keeps the SHA-256 of the PNG so ``verify()`` can detect files
that were modified or lost after capture.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from picamtest.storage.png import decode_png, encode_png

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    path TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    target TEXT NOT NULL,
    source TEXT NOT NULL,
    metadata TEXT NOT NULL,
    tags TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_created ON images (created_at);
CREATE TABLE IF NOT EXISTS check_results (
    image_id TEXT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    check_name TEXT NOT NULL,
    status TEXT NOT NULL,
    score REAL,
    details TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (image_id, check_name)
);
"""


class StoreError(RuntimeError):
    """Raised for missing records or inconsistent files."""


@dataclass
class ImageRecord:
    id: str
    created_at: str
    path: str
    width: int
    height: int
    size_bytes: int
    sha256: str
    target: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "width": self.width,
            "height": self.height,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "target": self.target,
            "source": self.source,
            "metadata": self.metadata,
            "tags": self.tags,
            "checks": self.checks,
        }


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return str(value)


def dumps(value: Any) -> str:
    return json.dumps(value, default=_json_default, sort_keys=True)


class ImageStore:
    """Thread-safe store; one SQLite connection guarded by a lock."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.images_dir = self.root / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.root / "index.sqlite3", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # Writes --------------------------------------------------------------

    def save(
        self,
        image: np.ndarray,
        target: str = "unknown",
        source: str = "camera0",
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        now: datetime | None = None,
    ) -> ImageRecord:
        """Encode ``image`` as PNG, write it and index it. Returns the record."""
        now = now or datetime.now(timezone.utc)
        image_id = uuid.uuid4().hex[:16]
        rel = Path("images") / now.strftime("%Y/%m/%d") / f"{image_id}.png"
        blob = encode_png(image, text={"picamtest-id": image_id, "target": target})
        digest = hashlib.sha256(blob).hexdigest()
        full = self.root / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        tmp = full.with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.replace(full)
        record = ImageRecord(
            id=image_id,
            created_at=now.isoformat(timespec="milliseconds"),
            path=rel.as_posix(),
            width=int(image.shape[1]),
            height=int(image.shape[0]),
            size_bytes=len(blob),
            sha256=digest,
            target=target,
            source=source,
            metadata=dict(metadata or {}),
            tags=sorted(set(tags or [])),
        )
        with self._lock:
            self._db.execute(
                "INSERT INTO images VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    record.id,
                    record.created_at,
                    record.path,
                    record.width,
                    record.height,
                    record.size_bytes,
                    record.sha256,
                    record.target,
                    record.source,
                    dumps(record.metadata),
                    dumps(record.tags),
                ),
            )
            self._db.commit()
        return record

    def save_check_result(self, image_id: str, check_name: str, status: str, score: float | None, details: dict) -> None:
        self.get(image_id)
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO check_results VALUES (?,?,?,?,?,?)",
                (
                    image_id,
                    check_name,
                    status,
                    score,
                    dumps(details),
                    datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                ),
            )
            self._db.commit()

    def add_tags(self, image_id: str, tags: list[str]) -> ImageRecord:
        record = self.get(image_id)
        merged = sorted(set(record.tags) | set(tags))
        with self._lock:
            self._db.execute("UPDATE images SET tags = ? WHERE id = ?", (dumps(merged), image_id))
            self._db.commit()
        return self.get(image_id)

    def delete(self, image_id: str) -> None:
        record = self.get(image_id)
        with self._lock:
            self._db.execute("DELETE FROM images WHERE id = ?", (image_id,))
            self._db.commit()
        (self.root / record.path).unlink(missing_ok=True)

    # Reads ---------------------------------------------------------------

    def _row_to_record(self, row: sqlite3.Row, with_checks: bool = True) -> ImageRecord:
        record = ImageRecord(
            id=row["id"],
            created_at=row["created_at"],
            path=row["path"],
            width=row["width"],
            height=row["height"],
            size_bytes=row["size_bytes"],
            sha256=row["sha256"],
            target=row["target"],
            source=row["source"],
            metadata=json.loads(row["metadata"]),
            tags=json.loads(row["tags"]),
        )
        if with_checks:
            for r in self._db.execute(
                "SELECT check_name, status, score, details FROM check_results WHERE image_id = ? ORDER BY check_name",
                (record.id,),
            ):
                record.checks[r["check_name"]] = {
                    "status": r["status"],
                    "score": r["score"],
                    "details": json.loads(r["details"]),
                }
        return record

    def get(self, image_id: str) -> ImageRecord:
        with self._lock:
            row = self._db.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
            if row is None:
                raise StoreError(f"no image with id {image_id!r}")
            return self._row_to_record(row)

    def exists(self, image_id: str) -> bool:
        with self._lock:
            return self._db.execute("SELECT 1 FROM images WHERE id = ?", (image_id,)).fetchone() is not None

    def read_bytes(self, image_id: str) -> bytes:
        record = self.get(image_id)
        path = self.root / record.path
        if not path.exists():
            raise StoreError(f"image file missing for {image_id}: {record.path}")
        return path.read_bytes()

    def load(self, image_id: str) -> np.ndarray:
        image, _ = decode_png(self.read_bytes(image_id))
        return image

    def list(
        self,
        limit: int = 50,
        offset: int = 0,
        target: str | None = None,
        tag: str | None = None,
    ) -> list[ImageRecord]:
        if limit < 1 or limit > 1000 or offset < 0:
            raise StoreError("limit must be in [1, 1000] and offset >= 0")
        sql = "SELECT * FROM images"
        clauses, params = [], []
        if target:
            clauses.append("target = ?")
            params.append(target)
        if tag:
            # Tags are a JSON list; match the quoted value.
            clauses.append("tags LIKE ?")
            params.append(f'%"{tag}"%')
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC, id LIMIT ? OFFSET ?"
        params += [limit, offset]
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
            return [self._row_to_record(r, with_checks=False) for r in rows]

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM images").fetchone()[0])

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total, size = self._db.execute("SELECT COUNT(*), COALESCE(SUM(size_bytes), 0) FROM images").fetchone()
            by_target = {
                r[0]: r[1] for r in self._db.execute("SELECT target, COUNT(*) FROM images GROUP BY target")
            }
            by_status = {
                r[0]: r[1] for r in self._db.execute("SELECT status, COUNT(*) FROM check_results GROUP BY status")
            }
        return {"images": total, "bytes": size, "by_target": by_target, "check_status": by_status}

    def verify(self) -> list[dict[str, str]]:
        """Return a list of problems: missing files or checksum mismatches."""
        problems = []
        with self._lock:
            rows = self._db.execute("SELECT id, path, sha256 FROM images").fetchall()
        for row in rows:
            path = self.root / row["path"]
            if not path.exists():
                problems.append({"id": row["id"], "problem": "missing"})
            elif hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                problems.append({"id": row["id"], "problem": "checksum_mismatch"})
        return problems
