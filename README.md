# AI Image Studio

AI Image Studio is an OpenAI-powered Streamlit application for captioning, editing, versioning, and searching images. The project mirrors the capabilities of the original AI-powered image editing platform while using a refreshed set of module, class, and function names.

## Features

- Upload and automatically caption images using OpenAI's vision capabilities.
- Generate step-by-step edit plans from natural language prompts and apply them locally with Pillow.
- Maintain full revision history for every image, including explanations of each edit.
- Rebuild and store text embeddings for captions and prompts to enable semantic search.
- Browse the catalog with a Streamlit UI, view histories, and trigger additional edits.

## Project Layout

```
app/
  studio_interface.py   # Streamlit entry point
scripts/
  action_playground.py  # Inspect edit plans from the CLI
  refresh_vectors.py    # Rebuild embeddings for all assets
  health_check.py       # End-to-end smoke test
src/
  actions.py            # Natural language edit planner and executor
  catalog.py            # Persistence helpers for assets and revisions
  describer.py          # Image captioning wrapper
  finder.py             # Semantic search helpers
  settings.py           # Path and environment utilities
  vectors.py            # Text embedding utilities
```

## Getting Started

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables**
   ```bash
   $Env:OPENAI_API_KEY = "your-api-key"
   ```

3. **Run the Streamlit application**
   ```bash
   streamlit run app/studio_interface.py
   ```

## Scripts

- `python scripts/action_playground.py --list` — inspect the catalog and preview generated edit plans.
- `python scripts/refresh_vectors.py` — rebuild embeddings for all stored assets.
- `python scripts/health_check.py` — perform an end-to-end test, including captioning, editing, and searching.

## Requirements

See `requirements.txt` for a full dependency list.
