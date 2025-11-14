"""Utilities for producing vector embeddings from text."""
from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np
from openai import OpenAI

from .settings import fetch_openai_api_key


class VectorService:
    def __init__(self, client: Optional[OpenAI] = None, model: str = "text-embedding-3-small") -> None:
        api_key = fetch_openai_api_key()
        if client is not None:
            self._client = client
        else:
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not configured")
            self._client = OpenAI(api_key=api_key)
        self._model = model

    def generate(self, text: str) -> List[float]:
        sanitized = text.strip()
        if not sanitized:
            raise ValueError("Cannot generate embeddings for empty text")
        response = self._client.embeddings.create(
            model=self._model,
            input=sanitized,
        )
        vector = response.data[0].embedding
        return vector


def cosine_score(a: Iterable[float], b: Iterable[float]) -> float:
    first = np.array(list(a), dtype=np.float32)
    second = np.array(list(b), dtype=np.float32)
    if first.size == 0 or second.size == 0:
        return 0.0
    denom = np.linalg.norm(first) * np.linalg.norm(second)
    if denom == 0:
        return 0.0
    return float(np.dot(first, second) / denom)
