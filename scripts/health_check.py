from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PIL import Image

from src.actions import TransformationPlanner, register_revision
from src.catalog import AssetEntry, ImageCatalog
from src.describer import ImageNarrationGateway
from src.finder import LibraryFinder
from src.settings import ASSET_IMAGE_DIR, initialize_directories
from src.vectors import VectorService


def main() -> None:
    initialize_directories()
    smoke_dir = ASSET_IMAGE_DIR / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    base_image_path = smoke_dir / "smoketest.png"

    image = Image.new("RGB", (256, 256), color=(64, 128, 192))
    image.save(base_image_path)

    narrator = ImageNarrationGateway()
    caption = narrator.summarize_image(base_image_path)
    print(f"Caption: {caption}")

    metadata_path = Path("data/metadata_smoketest.json")
    catalog = ImageCatalog(path=metadata_path)

    entry = AssetEntry.bootstrap(
        image_id=base_image_path.stem,
        file_path=base_image_path,
        original_filename=base_image_path.name,
        caption=caption,
    )
    catalog.add_asset(entry)

    edit_prompt = "Convert the image to grayscale"
    planner = TransformationPlanner()
    plan = planner.draft_actions(entry, edit_prompt)
    print(f"Plan: {json.dumps(plan)}")

    new_version_path = None
    if plan.get("operations"):
        result = planner.execute_plan(entry, edit_prompt)
        revision = register_revision(entry, result, edit_prompt)
        catalog.append_revision(entry.image_id, revision)
        new_version_path = Path(revision.file_path)
        print(f"Generated version at: {new_version_path}")
    else:
        print("No operations produced; skipping edit application.")

    vector_service = VectorService()
    vector_sample = vector_service.generate("test search query")
    print(f"Embedding length: {len(vector_sample)}")

    finder = LibraryFinder(catalog, vector_service=vector_service)
    search_results = finder.locate("grayscale image", top_k=1)
    print("Search results:", [(item.record.image_id, round(item.score, 4)) for item in search_results])

    base_image_path.unlink(missing_ok=True)
    if new_version_path is not None:
        new_version_path.unlink(missing_ok=True)
    if metadata_path.exists():
        metadata_path.unlink()
    if smoke_dir.exists():
        try:
            smoke_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
