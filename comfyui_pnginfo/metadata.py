from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from PIL import Image

from comfyui_pnginfo.parser import convert_info_to_infotext


JSON_METADATA_KEYS = ("prompt", "workflow")


def image_size(image: Image.Image | Any) -> tuple[int, int] | None:
    width = getattr(image, "width", None)
    height = getattr(image, "height", None)
    if isinstance(width, int) and isinstance(height, int):
        return width, height
    return None


def extract_comfy_metadata(image: Image.Image | Any) -> dict[str, Any]:
    info = dict(getattr(image, "info", None) or {})
    result: dict[str, Any] = {
        "has_comfy_metadata": False,
        "raw_keys": sorted(str(key) for key in info.keys()),
        "prompt": None,
        "workflow": None,
        "parameters": info.get("parameters"),
        "a1111_infotext": None,
        "conversion_notes": [],
        "selected_sampler": None,
        "sampler_candidates": [],
    }

    for key in JSON_METADATA_KEYS:
        value = _loads_json(info.get(key))
        if value is not None:
            result[key] = value
            result["has_comfy_metadata"] = True

    converted = convert_info_to_infotext(info, image_size=image_size(image))
    if converted:
        result["a1111_infotext"] = converted.infotext
        result["conversion_notes"] = converted.notes
        result["selected_sampler"] = {
            "sampler_id": converted.sampler_id,
            "save_id": converted.save_id,
        }
        result["sampler_candidates"] = [asdict(candidate) for candidate in (converted.candidates or [])]

    return result


def metadata_to_json(metadata: dict[str, Any]) -> str:
    return json.dumps(metadata, ensure_ascii=False, indent=2)


def _loads_json(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return json.loads(value)
    except Exception:
        return None
