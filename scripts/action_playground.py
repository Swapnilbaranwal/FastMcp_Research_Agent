"""CLI helper to experiment with the transformation planner."""
from __future__ import annotations

import argparse
import json
import sys

from src.actions import TransformationPlanner
from src.catalog import ImageCatalog


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview the edit plan generated for a prompt.")
    parser.add_argument("image_id", nargs="?", help="ID of the image to target")
    parser.add_argument("prompt", nargs="?", help="Natural language edit instruction")
    parser.add_argument(
        "--list",
        action="store_true",
        help="List image IDs and exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    catalog = ImageCatalog()
    if args.list:
        print("Available image IDs:")
        for entry in catalog.list_assets():
            print(f"- {entry.image_id}: {entry.caption}")
        return 0

    if args.image_id is None or args.prompt is None:
        print("Provide both image_id and prompt, or pass --list to inspect available images.", file=sys.stderr)
        return 1

    entry = catalog.get_asset(args.image_id)
    if entry is None:
        print(f"No image found with id {args.image_id}", file=sys.stderr)
        return 1

    planner = TransformationPlanner()
    plan = planner.draft_actions(entry, args.prompt)
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
