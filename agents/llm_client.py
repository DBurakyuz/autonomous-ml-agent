import base64
import copy
import json
import os
import time
from pathlib import Path
from typing import Type, TypeVar

from google import genai
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def _inline_schema_defs(schema: dict) -> dict:
    """Pydantic model_json_schema() çıktısındaki $defs referanslarını düzleştirir."""
    schema = copy.deepcopy(schema)
    defs = schema.pop("$defs", {})

    def _resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                ref_name = node["$ref"].split("/")[-1]
                return _resolve(copy.deepcopy(defs.get(ref_name, {})))
            node.pop("title", None)
            node.pop("default", None)
            return {k: _resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        return node

    return _resolve(schema)


class GeminiFreeClient:
    """
    Resmi google-genai SDK (>=3.5, Interactions API) sarmalayıcısı.
    - Ücretsiz katman (Free Tier) dostu: gemini-4-hydrogen / gemini-3.5-flash-lite kullanır.
    - Grounding (Google Search) eklemez (Free Tier'da kapalı olduğu için %100 ücretsiz kalır).
    - 429 dakikalık kota aşımında otomatik üstel bekleme (exponential backoff) uygular.
    """

    def __init__(self, api_key: str | None = None, model: str = "gemini-4-hydrogen"):
        key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        self.has_key = bool(key)
        self.model = model
        self.client = genai.Client(api_key=key) if self.has_key else None
        self.last_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    @staticmethod
    def _extract_usage(interaction) -> dict:
        u = getattr(interaction, "usage", None)
        if u is None:
            return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        inp = int(getattr(u, "total_input_tokens", None) or getattr(u, "input_tokens", None) or 0)
        out = int(getattr(u, "total_output_tokens", None) or getattr(u, "output_tokens", None) or 0)
        tot = int(getattr(u, "total_tokens", None) or (inp + out))
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}

    def generate_structured(
        self,
        prompt: str,
        schema_cls: Type[T],
        system_instruction: str = "",
        max_retries: int = 3,
    ) -> T:
        if not self.has_key or self.client is None:
            raise RuntimeError("GEMINI_API_KEY tanımlı değil.")

        clean_schema = _inline_schema_defs(schema_cls.model_json_schema())
        last_err = None
        for attempt in range(max_retries):
            try:
                kwargs = {
                    "model": self.model,
                    "input": prompt,
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": clean_schema,
                    },
                    "store": False,
                }
                if system_instruction:
                    kwargs["system_instruction"] = system_instruction
                interaction = self.client.interactions.create(**kwargs)
                self.last_usage = self._extract_usage(interaction)
                raw_txt = (interaction.output_text or "").strip()
                return schema_cls.model_validate_json(raw_txt)
            except Exception as exc:
                last_err = exc
                err_str = str(exc).lower()
                if "429" in err_str or "quota" in err_str or "rate" in err_str:
                    time.sleep(6 * (attempt + 1))
                else:
                    time.sleep(2)
        raise RuntimeError(f"Gemini yapılandırılmış çıktı hatası: {last_err}")

    def inspect_image_structured(
        self,
        image_path: Path,
        prompt: str,
        schema_cls: Type[T],
    ) -> T:
        if not self.has_key or self.client is None:
            raise RuntimeError("GEMINI_API_KEY tanımlı değil.")

        img_b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        clean_schema = _inline_schema_defs(schema_cls.model_json_schema())

        interaction = self.client.interactions.create(
            model=self.model,
            input=[
                {"type": "text", "text": prompt},
                {"type": "image", "data": img_b64, "mime_type": "image/png"},
            ],
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": clean_schema,
            },
            store=False,
        )
        self.last_usage = self._extract_usage(interaction)
        return schema_cls.model_validate_json((interaction.output_text or "").strip())
