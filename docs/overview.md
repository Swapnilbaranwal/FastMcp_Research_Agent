# System Overview

AI Image Studio shares the same architecture as the reference implementation while adopting new module and class names. The flow is:

1. `src/describer.py` — `ImageNarrationGateway` generates base captions for newly uploaded assets.
2. `src/actions.py` — `TransformationPlanner` interprets free-form edit prompts and applies them using Pillow.
3. `src/catalog.py` — `ImageCatalog` persists assets, revision history, and embeddings in `data/metadata.json`.
4. `src/vectors.py` — `VectorService` creates text embeddings; `src/finder.py` uses them for semantic search.
5. `app/studio_interface.py` — Streamlit UI for uploads, browsing, searching, and editing.

Scripts in `scripts/` wrap the core flows for quick command-line checks.
