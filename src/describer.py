"""High-level wrapper that turns an image into a short description."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

from openai import OpenAI

from .settings import fetch_openai_api_key


class ImageNarrationGateway:
    def __init__(self, client: Optional[OpenAI] = None) -> None:
        api_key = fetch_openai_api_key()
        if client is not None:
            self._client = client
        else:
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not configured")
            self._client = OpenAI(api_key=api_key)

    def summarize_image(self, image_path: Path) -> str:
        """Generate a concise caption for the supplied image file."""
        with image_path.open("rb") as handle:
            payload = handle.read()
        encoded = base64.b64encode(payload).decode("utf-8")
        prompt = "Provide a concise, natural-language caption for this image."
        response = self._client.responses.create(
            model="gpt-4.1-mini",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": f"data:image/png;base64,{encoded}"},
                    ],
                }
            ],
        )
        return response.output_text.strip()
