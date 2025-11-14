"""Translate natural language prompts into concrete image transformations."""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from openai import OpenAI

from .catalog import AssetEntry, AssetRevision
from .settings import ASSET_IMAGE_DIR, fetch_openai_api_key

ALLOWED_TRANSFORMATIONS = {
    "grayscale": "Convert the image to grayscale.",
    "blur": "Apply a Gaussian blur. Use 'radius' argument (default 2.0).",
    "brightness": "Adjust brightness via factor >0 (1 = original).",
    "contrast": "Adjust contrast via factor >0 (1 = original).",
    "rotate": "Rotate image by degrees. Use 'degrees' argument (positive rotates counter-clockwise).",
    "flip_horizontal": "Flip image across the vertical axis.",
    "flip_vertical": "Flip image across the horizontal axis.",
    "sharpen": "Sharpen the image. Use 'factor' argument (1 = original, >1 sharper).",
}


@dataclass
class EditOutcome:
    new_path: Path
    plan: Dict[str, Any]


class TransformationPlanner:
    def __init__(self, client: Optional[OpenAI] = None) -> None:
        api_key = fetch_openai_api_key()
        if client is not None:
            self._client = client
        else:
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not configured")
            self._client = OpenAI(api_key=api_key)

    def draft_actions(self, record: AssetEntry, prompt: str) -> Dict[str, Any]:
        supported = "\n".join(f"- {name}: {desc}" for name, desc in ALLOWED_TRANSFORMATIONS.items())
        latest_version = record.latest_revision()
        with Path(latest_version.file_path).open("rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("utf-8")

        prompt_text = (
            "Image caption: {caption}\n"
            "Available operations:\n{supported}\n"
            "User prompt: {prompt}\n"
            "Return JSON with operations list and short explanation."
        ).format(caption=record.caption, supported=supported, prompt=prompt)

        response = self._client.responses.create(
            model="gpt-4.1-mini",
            input=[
                {
                    "role": "system",
                    "content": (
                        "You translate natural language editing requests into a JSON plan. "
                        "Output only valid JSON with keys 'operations' (array) and optional 'explanation'. "
                        "Use only the supported operations provided. If no operations apply, return {\"operations\": []}."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt_text},
                        {"type": "input_image", "image_url": f"data:image/png;base64,{encoded}"},
                    ],
                },
            ],
        )
        content = (response.output_text or "").strip()
        if content.startswith("```"):
            trimmed = content.strip("`")
            newline_index = trimmed.find("\n")
            if newline_index != -1:
                content = trimmed[newline_index + 1 :].strip()
            else:
                content = trimmed
        if not content:
            raise RuntimeError("OpenAI response did not include an editing plan.")
        try:
            plan = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Failed to parse editing plan from OpenAI response.") from exc
        plan.setdefault("operations", [])
        return plan

    def execute_plan(self, record: AssetEntry, prompt: str) -> EditOutcome:
        plan = self.draft_actions(record, prompt)
        operations: List[Dict[str, Any]] = plan.get("operations", [])
        if not operations:
            raise RuntimeError("The editing plan did not include any operations.")
        latest_version = record.latest_revision()
        source_path = Path(latest_version.file_path)
        new_filename = f"{record.image_id}_{uuid4().hex}.png"
        target_path = ASSET_IMAGE_DIR / new_filename
        with Image.open(source_path) as base_image:
            working = base_image.convert("RGBA")
            for operation in operations:
                working = self._apply_single_action(working, operation)
            working.convert("RGBA").save(target_path)
        return EditOutcome(new_path=target_path, plan=plan)

    def _apply_single_action(self, image: Image.Image, operation: Dict[str, Any]) -> Image.Image:
        name = operation.get("name")
        arguments = operation.get("arguments", {}) or {}
        if name == "grayscale":
            return ImageOps.grayscale(image).convert("RGB")
        if name == "blur":
            radius = float(arguments.get("radius", 2.0))
            return image.filter(ImageFilter.GaussianBlur(radius=radius))
        if name == "brightness":
            factor = float(arguments.get("factor", 1.1))
            return ImageEnhance.Brightness(image).enhance(factor)
        if name == "contrast":
            factor = float(arguments.get("factor", 1.1))
            return ImageEnhance.Contrast(image).enhance(factor)
        if name == "rotate":
            degrees = float(arguments.get("degrees", 0))
            return image.rotate(degrees, expand=True)
        if name == "flip_horizontal":
            return ImageOps.mirror(image)
        if name == "flip_vertical":
            return ImageOps.flip(image)
        if name == "sharpen":
            factor = float(arguments.get("factor", 1.5))
            return ImageEnhance.Sharpness(image).enhance(factor)
        return image


def register_revision(record: AssetEntry, edit_outcome: EditOutcome, prompt: str) -> AssetRevision:
    operations: List[Dict[str, Any]] = edit_outcome.plan.get("operations", [])
    explanation = edit_outcome.plan.get("explanation")
    return AssetRevision(
        version_id=uuid4().hex,
        file_path=str(edit_outcome.new_path.as_posix()),
        created_at=datetime.utcnow().isoformat() + "Z",
        prompt=prompt,
        operations=operations,
        explanation=explanation,
    )
