"""Regenerate embeddings for all assets in the catalog."""
from __future__ import annotations

import argparse
import sys

from src.finder import LibraryFinder
from src.catalog import ImageCatalog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate embeddings for every stored image.")
    parser.parse_args(argv)
    catalog = ImageCatalog()
    finder = LibraryFinder(catalog)
    updated = finder.refresh_all()
    print(f"Reindexed {len(updated)} image(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
