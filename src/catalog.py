"""Persistence helpers for tracking images and their revision history."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .settings import CATALOG_PATH, initialize_directories


def _timestamp_now() -> str:
    return datetime.utcnow().isoformat() + "Z"


@dataclass
class AssetRevision:
    version_id: str
    file_path: str
    created_at: str
    prompt: Optional[str]
    operations: List[Dict[str, Any]]
    explanation: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version_id": self.version_id,
            "file_path": self.file_path,
            "created_at": self.created_at,
            "prompt": self.prompt,
            "operations": self.operations,
            "explanation": self.explanation,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "AssetRevision":
        return cls(
            version_id=payload["version_id"],
            file_path=payload["file_path"],
            created_at=payload["created_at"],
            prompt=payload.get("prompt"),
            operations=payload.get("operations", []),
            explanation=payload.get("explanation"),
        )


@dataclass
class AssetEntry:
    image_id: str
    original_filename: str
    caption: str
    uploaded_at: str
    versions: List[AssetRevision] = field(default_factory=list)
    embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "original_filename": self.original_filename,
            "caption": self.caption,
            "uploaded_at": self.uploaded_at,
            "versions": [revision.to_dict() for revision in self.versions],
            "embedding": self.embedding,
        }

    def latest_revision(self) -> AssetRevision:
        return self.versions[-1]

    @classmethod
    def bootstrap(cls, image_id: str, file_path: Path, original_filename: str, caption: str) -> "AssetEntry":
        timestamp = _timestamp_now()
        seed_revision = AssetRevision(
            version_id="original",
            file_path=str(file_path.as_posix()),
            created_at=timestamp,
            prompt=None,
            operations=[{"name": "original"}],
            explanation="Initial upload",
        )
        return cls(
            image_id=image_id,
            original_filename=original_filename,
            caption=caption,
            uploaded_at=timestamp,
            versions=[seed_revision],
        )

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "AssetEntry":
        versions_payload = payload.get("versions", [])
        versions = [AssetRevision.from_dict(item) for item in versions_payload]
        if not versions and "file_path" in payload:
            versions = [
                AssetRevision(
                    version_id="original",
                    file_path=payload["file_path"],
                    created_at=payload.get("uploaded_at", _timestamp_now()),
                    prompt=None,
                    operations=[{"name": "original"}],
                    explanation="Imported from legacy metadata",
                )
            ]
        embedding_payload = payload.get("embedding")
        if isinstance(embedding_payload, list):
            embedding = [float(value) for value in embedding_payload]
        else:
            embedding = None
        return cls(
            image_id=payload["image_id"],
            original_filename=payload.get("original_filename", ""),
            caption=payload.get("caption", ""),
            uploaded_at=payload.get("uploaded_at", _timestamp_now()),
            versions=versions,
            embedding=embedding,
        )


class ImageCatalog:
    def __init__(self, path: Path = CATALOG_PATH) -> None:
        initialize_directories()
        self._path = path
        if not self._path.exists():
            self._write_json({"images": []})

    def _read_json(self) -> Dict[str, Any]:
        with self._path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _write_json(self, payload: Dict[str, Any]) -> None:
        with self._path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def add_asset(self, entry: AssetEntry) -> None:
        data = self._read_json()
        images: List[Dict[str, Any]] = data.get("images", [])
        images.append(entry.to_dict())
        data["images"] = images
        self._write_json(data)

    def list_assets(self) -> List[AssetEntry]:
        data = self._read_json()
        return [AssetEntry.from_dict(item) for item in data.get("images", [])]

    def get_asset(self, image_id: str) -> Optional[AssetEntry]:
        for entry in self.list_assets():
            if entry.image_id == image_id:
                return entry
        return None

    def append_revision(self, image_id: str, revision: AssetRevision) -> AssetEntry:
        data = self._read_json()
        images: List[Dict[str, Any]] = data.get("images", [])
        for index, payload in enumerate(images):
            if payload.get("image_id") == image_id:
                versions = payload.setdefault("versions", [])
                versions.append(revision.to_dict())
                images[index] = payload
                data["images"] = images
                self._write_json(data)
                return AssetEntry.from_dict(payload)
        raise KeyError(f"Image with id {image_id} not found")

    def store_vector(self, image_id: str, embedding: List[float]) -> AssetEntry:
        data = self._read_json()
        images: List[Dict[str, Any]] = data.get("images", [])
        for index, payload in enumerate(images):
            if payload.get("image_id") == image_id:
                payload["embedding"] = embedding
                images[index] = payload
                data["images"] = images
                self._write_json(data)
                return AssetEntry.from_dict(payload)
        raise KeyError(f"Image with id {image_id} not found")
