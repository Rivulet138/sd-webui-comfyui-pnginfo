from __future__ import annotations

import sys
from pathlib import Path

EXTENSION_ROOT = Path(__file__).resolve().parents[1]
if str(EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(EXTENSION_ROOT))

from modules import images, script_callbacks

from comfyui_pnginfo.metadata import image_size
from comfyui_pnginfo.parser import convert_info_to_infotext
from comfyui_pnginfo.ui import create_ui


_original_read_info_from_image = None


def _patched_read_info_from_image(image):
    geninfo, items = _original_read_info_from_image(image)
    if geninfo:
        return geninfo, items

    image_info = dict(getattr(image, "info", None) or {})
    converted = convert_info_to_infotext(image_info, image_size=image_size(image))
    if not converted:
        return geninfo, items

    items = dict(items or {})
    items.setdefault("ComfyUI PNG Info", "\n".join(converted.notes))
    return converted.infotext, items


def install_patch():
    global _original_read_info_from_image
    if _original_read_info_from_image is not None:
        return
    _original_read_info_from_image = images.read_info_from_image
    images.read_info_from_image = _patched_read_info_from_image


def uninstall_patch():
    global _original_read_info_from_image
    if _original_read_info_from_image is None:
        return
    if images.read_info_from_image is _patched_read_info_from_image:
        images.read_info_from_image = _original_read_info_from_image
        _original_read_info_from_image = None


install_patch()
script_callbacks.on_ui_tabs(create_ui, name="comfyui_pnginfo")
script_callbacks.on_script_unloaded(uninstall_patch, name="comfyui_pnginfo")
