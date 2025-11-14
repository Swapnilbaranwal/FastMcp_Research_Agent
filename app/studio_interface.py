from __future__ import annotations

import io
from pathlib import Path
from typing import List
from uuid import uuid4

import streamlit as st

from src.actions import TransformationPlanner, register_revision
from src.catalog import AssetEntry, ImageCatalog
from src.describer import ImageNarrationGateway
from src.finder import LibraryFinder, compose_descriptor
from src.settings import ASSET_IMAGE_DIR, fetch_openai_api_key, initialize_directories
from src.vectors import VectorService


def persist_upload(file_obj: io.BytesIO, filename: str) -> Path:
    initialize_directories()
    image_id = uuid4().hex
    extension = Path(filename).suffix or ".png"
    target_path = ASSET_IMAGE_DIR / f"{image_id}{extension}"
    with target_path.open("wb") as handle:
        handle.write(file_obj.getbuffer())
    return target_path


def display_gallery(entries: List[AssetEntry], scores: dict[str, float] | None = None) -> None:
    if not entries:
        st.info("Upload images to populate the library.")
        return
    cols = st.columns(3)
    for index, entry in enumerate(entries):
        column = cols[index % 3]
        with column:
            latest = entry.latest_revision()
            st.image(latest.file_path, caption=entry.caption, use_column_width=True)
            extra = f"Uploaded: {entry.uploaded_at} · Versions: {len(entry.versions)}"
            if scores and entry.image_id in scores:
                extra += f" · Relevance: {scores[entry.image_id]:.2f}"
            st.caption(extra)
            if st.button("Edit", key=f"edit-{entry.image_id}"):
                st.session_state["selected_image_id"] = entry.image_id
                st.experimental_rerun()


def display_detail(entry: AssetEntry, catalog: ImageCatalog) -> None:
    st.header("Image Detail & Edit Mode")
    if st.button("Back to Library", key=f"back-{entry.image_id}"):
        st.session_state["selected_image_id"] = None
        st.experimental_rerun()
        return
    latest = entry.latest_revision()
    st.image(latest.file_path, caption=f"Latest version ({latest.created_at})", use_column_width=True)

    with st.form(key=f"edit-form-{entry.image_id}"):
        prompt = st.text_area("Describe the edit you want", height=120, key=f"prompt-{entry.image_id}")
        submitted = st.form_submit_button("Apply Edit")

    if submitted:
        prompt_text = prompt.strip()
        if not prompt_text:
            st.warning("Enter an edit instruction before submitting.")
            return
        if fetch_openai_api_key() is None:
            st.error("Set the OPENAI_API_KEY environment variable before editing.")
            return
        try:
            planner = TransformationPlanner()
            edit_outcome = planner.execute_plan(entry, prompt_text)
            revision = register_revision(entry, edit_outcome, prompt_text)
            updated = catalog.append_revision(entry.image_id, revision)
        except Exception as exc:
            st.error(f"Failed to apply edit: {exc}")
            return
        else:
            try:
                vector_service = VectorService()
                descriptor = compose_descriptor(updated)
                vector = vector_service.generate(descriptor)
                catalog.store_vector(updated.image_id, vector)
            except Exception as exc:
                st.warning(f"Edit applied but embedding refresh failed: {exc}")
            st.success("Edit applied successfully.")
            st.session_state["selected_image_id"] = updated.image_id
            st.experimental_rerun()
            return

    st.subheader("Version History")
    for revision in reversed(entry.versions):
        with st.expander(f"Version {revision.version_id} · {revision.created_at}"):
            st.image(revision.file_path, use_column_width=True)
            if revision.prompt:
                st.markdown(f"**Prompt:** {revision.prompt}")
            if revision.explanation:
                st.markdown(f"**Plan:** {revision.explanation}")
            if revision.operations:
                st.json(revision.operations)
    return


def main() -> None:
    st.set_page_config(page_title="AI Image Studio", layout="wide")
    st.title("AI Image Studio")
    st.caption("Upload, edit, version, and search images with OpenAI support.")

    catalog = ImageCatalog()
    entries = catalog.list_assets()

    if "selected_image_id" not in st.session_state:
        st.session_state["selected_image_id"] = None

    st.header("Upload a New Image")
    uploaded_file = st.file_uploader("Select an image", type=["png", "jpg", "jpeg", "webp"])

    vector_service: VectorService | None = None

    if uploaded_file is not None:
        if fetch_openai_api_key() is None:
            st.error("Set the OPENAI_API_KEY environment variable before uploading.")
        else:
            image_path = persist_upload(uploaded_file, uploaded_file.name)
            try:
                narrator = ImageNarrationGateway()
                caption = narrator.summarize_image(image_path)
            except Exception as exc:
                st.error(f"Failed to caption the image: {exc}")
                image_path.unlink(missing_ok=True)
            else:
                entry = AssetEntry.bootstrap(
                    image_id=image_path.stem,
                    file_path=image_path,
                    original_filename=uploaded_file.name,
                    caption=caption,
                )
                catalog.add_asset(entry)
                if vector_service is None:
                    vector_service = VectorService()
                descriptor = caption
                try:
                    vector = vector_service.generate(descriptor)
                    catalog.store_vector(entry.image_id, vector)
                except Exception as exc:
                    st.warning(f"Image uploaded but embedding failed: {exc}")
                st.success("Image uploaded and captioned successfully.")
                entries = catalog.list_assets()

    st.header("Image Library")
    search_query = st.text_input("Search images", key="search-box", placeholder="e.g., sunset beach with palm trees")
    scores: dict[str, float] | None = None
    if search_query.strip():
        try:
            finder = LibraryFinder(catalog)
            results = finder.locate(search_query)
        except Exception as exc:
            st.error(f"Search failed: {exc}")
        else:
            if results:
                entries = [item.record for item in results]
                scores = {item.record.image_id: item.score for item in results}
                st.caption(f"Showing {len(results)} result(s) for '{search_query}'.")
            else:
                entries = []
                st.info("No images matched your search.")

    display_gallery(entries, scores=scores)

    selected_id = st.session_state.get("selected_image_id")
    if selected_id:
        selected_entry = next((item for item in entries if item.image_id == selected_id), None)
        if selected_entry is None:
            st.warning("Selected image is not available.")
        else:
            display_detail(selected_entry, catalog)

    if not search_query.strip():
        st.caption("Tip: Use natural language search to find images by content or edit prompts.")


if __name__ == "__main__":
    main()
