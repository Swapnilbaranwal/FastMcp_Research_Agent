"""Configuration helpers for directories and environment access."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = PROJECT_ROOT / "data"
ASSET_IMAGE_DIR = ARCHIVE_DIR / "images"
CATALOG_PATH = ARCHIVE_DIR / "metadata.json"

OPENAI_KEY_ENV = "OPENAI_API_KEY"


def initialize_directories() -> None:
    """Create required folders when they are missing."""
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def fetch_openai_api_key() -> str | None:
    """Load the OpenAI API key from the environment when provided."""
    return os.environ.get(OPENAI_KEY_ENV)
