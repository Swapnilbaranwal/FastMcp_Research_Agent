"""Semantic lookup utilities for the asset catalog."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from .catalog import AssetEntry, ImageCatalog
from .vectors import VectorService, cosine_score


def compose_descriptor(entry: AssetEntry) -> str:
    prompts = [revision.prompt for revision in entry.versions if revision.prompt]
    prompt_summary = " \n".join(prompts)
    text = "\n".join(
        filter(
            None,
            [
                entry.caption,
                prompt_summary,
            ],
        )
    )
    stripped = text.strip()
    if stripped:
        return stripped
    return entry.original_filename


@dataclass
class MatchResult:
    record: AssetEntry
    score: float


class LibraryFinder:
    def __init__(self, catalog: ImageCatalog, vector_service: VectorService | None = None) -> None:
        self._catalog = catalog
        self._vectors = vector_service or VectorService()

    def ensure_vector(self, entry: AssetEntry) -> AssetEntry:
        if entry.embedding:
            return entry
        descriptor = compose_descriptor(entry)
        vector = self._vectors.generate(descriptor)
        return self._catalog.store_vector(entry.image_id, vector)

    def locate(self, query: str, top_k: int = 12) -> List[MatchResult]:
        sanitized = query.strip()
        if not sanitized:
            raise ValueError("Query must not be empty")
        query_vector = self._vectors.generate(sanitized)
        results: List[MatchResult] = []
        for entry in self._catalog.list_assets():
            hydrated = self.ensure_vector(entry)
            if not hydrated.embedding:
                continue
            score = cosine_score(hydrated.embedding, query_vector)
            results.append(MatchResult(record=hydrated, score=score))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]

    def refresh_all(self) -> Sequence[AssetEntry]:
        updated: List[AssetEntry] = []
        for entry in self._catalog.list_assets():
            refreshed = self.ensure_vector(entry)
            updated.append(refreshed)
        return updated
