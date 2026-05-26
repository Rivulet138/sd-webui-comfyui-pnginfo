from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any


SAMPLER_TYPES = {
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "SamplerCustomAdvanced",
}

CUSTOM_SAMPLER_TYPES = {
    "SamplerCustom",
    "SamplerCustomAdvanced",
}

CHECKPOINT_TYPES = {
    "CheckpointLoader",
    "CheckpointLoaderSimple",
    "CheckpointLoaderSimpleWithNoiseSelect",
}

TEXT_TYPES = {
    "CLIPTextEncode",
    "CLIPTextEncodeSDXL",
    "CLIPTextEncodeSDXLRefiner",
}

LATENT_TYPES = {
    "EmptyLatentImage",
    "EmptySD3LatentImage",
    "EmptyHunyuanLatentVideo",
    "EmptyLatentVideo",
}

LORA_TYPES = {
    "LoraLoader",
    "LoraLoaderModelOnly",
}

VAE_TYPES = {
    "VAELoader",
}

GUIDER_TYPES = {
    "BasicGuider",
    "BasicCFGGuider",
    "CFGGuider",
    "DualCFGGuider",
}

SAMPLER_SELECT_TYPES = {
    "KSamplerSelect",
}

SCHEDULER_TYPES = {
    "BasicScheduler",
    "AlignYourStepsScheduler",
    "SDTurboScheduler",
    "SplitSigmas",
}

NOISE_TYPES = {
    "RandomNoise",
    "DisableNoise",
}

SEED_CONTROL_VALUES = {
    "fixed",
    "increment",
    "decrement",
    "randomize",
}


@dataclass(frozen=True)
class SamplerCandidate:
    sampler_id: str
    sampler_type: str
    save_id: str | None = None
    distance: int | None = None


@dataclass
class ComfyInfotext:
    infotext: str
    notes: list[str]
    sampler_id: str | None = None
    save_id: str | None = None
    candidates: list[SamplerCandidate] | None = None


def convert_info_to_infotext(info: dict[str, Any], image_size: tuple[int, int] | None = None) -> ComfyInfotext | None:
    """Convert ComfyUI PNG metadata to an A1111-style infotext when possible."""
    prompt_graph = _loads_json(info.get("prompt"))
    workflow_graph = _loads_json(info.get("workflow"))

    if isinstance(prompt_graph, dict):
        converted = _convert_prompt_graph(prompt_graph, image_size=image_size)
        if converted:
            return converted

    if isinstance(workflow_graph, dict):
        converted = _convert_workflow_graph(workflow_graph, image_size=image_size)
        if converted:
            return converted

    return None


def _loads_json(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return json.loads(value)
    except Exception:
        return None


def _node_type(node: dict[str, Any]) -> str:
    return str(node.get("class_type") or node.get("type") or "")


def _as_link(value: Any) -> str | None:
    if isinstance(value, (list, tuple)) and value:
        return str(value[0])
    return None


def _sort_node_ids(ids: list[str]) -> list[str]:
    def key(value: str):
        try:
            return (0, int(value))
        except ValueError:
            return (1, value)

    return sorted(ids, key=key)


def _find_upstream_node(
    graph: dict[str, dict[str, Any]],
    start_id: str | None,
    wanted_types: set[str],
    *,
    max_depth: int = 32,
) -> tuple[str, dict[str, Any]] | None:
    if start_id is None or start_id not in graph or max_depth <= 0:
        return None

    node = graph[start_id]
    if _node_type(node) in wanted_types:
        return start_id, node

    inputs = node.get("inputs") or {}
    for value in inputs.values():
        link = _as_link(value)
        found = _find_upstream_node(graph, link, wanted_types, max_depth=max_depth - 1)
        if found:
            return found

    return None


def _find_all_upstream_nodes(
    graph: dict[str, dict[str, Any]],
    start_id: str | None,
    wanted_types: set[str],
    *,
    max_depth: int = 48,
    seen: set[str] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    if start_id is None or start_id not in graph or max_depth <= 0:
        return []

    seen = seen or set()
    if start_id in seen:
        return []
    seen.add(start_id)

    node = graph[start_id]
    results: list[tuple[str, dict[str, Any]]] = []
    if _node_type(node) in wanted_types:
        results.append((start_id, node))

    inputs = node.get("inputs") or {}
    for value in inputs.values():
        link = _as_link(value)
        results.extend(_find_all_upstream_nodes(graph, link, wanted_types, max_depth=max_depth - 1, seen=seen))

    return results


def _find_upstream_node_with_distance(
    graph: dict[str, dict[str, Any]],
    start_id: str | None,
    wanted_types: set[str],
    *,
    max_depth: int = 64,
    distance: int = 0,
    seen: set[str] | None = None,
) -> tuple[str, dict[str, Any], int] | None:
    if start_id is None or start_id not in graph or max_depth < 0:
        return None

    seen = seen or set()
    if start_id in seen:
        return None
    seen.add(start_id)

    node = graph[start_id]
    if _node_type(node) in wanted_types:
        return start_id, node, distance

    for value in (node.get("inputs") or {}).values():
        link = _as_link(value)
        found = _find_upstream_node_with_distance(
            graph,
            link,
            wanted_types,
            max_depth=max_depth - 1,
            distance=distance + 1,
            seen=seen,
        )
        if found:
            return found

    return None


def _sampler_candidates(graph: dict[str, dict[str, Any]]) -> list[SamplerCandidate]:
    candidates: list[SamplerCandidate] = []
    seen: set[tuple[str, str | None]] = set()
    save_nodes = [
        node_id
        for node_id, node in graph.items()
        if "SaveImage" in _node_type(node) or _node_type(node).lower().startswith("save")
    ]

    for save_id in _sort_node_ids(save_nodes):
        found = _find_upstream_node_with_distance(graph, save_id, SAMPLER_TYPES)
        if found:
            sampler_id, sampler_node, distance = found
            key = (sampler_id, save_id)
            if key not in seen:
                seen.add(key)
                candidates.append(
                    SamplerCandidate(
                        sampler_id=sampler_id,
                        sampler_type=_node_type(sampler_node),
                        save_id=save_id,
                        distance=distance,
                    )
                )

    sampler_ids = [node_id for node_id, node in graph.items() if _node_type(node) in SAMPLER_TYPES]
    for sampler_id in _sort_node_ids(sampler_ids):
        if any(candidate.sampler_id == sampler_id for candidate in candidates):
            continue
        key = (sampler_id, None)
        seen.add(key)
        candidates.append(
            SamplerCandidate(
                sampler_id=sampler_id,
                sampler_type=_node_type(graph[sampler_id]),
                save_id=None,
                distance=None,
            )
        )

    return candidates


def _choose_sampler_candidate(graph: dict[str, dict[str, Any]]) -> tuple[SamplerCandidate | None, list[SamplerCandidate]]:
    candidates = _sampler_candidates(graph)
    if not candidates:
        return None, []

    with_save = [candidate for candidate in candidates if candidate.save_id is not None]
    if with_save:
        return sorted(
            with_save,
            key=lambda candidate: (
                *_sort_key_parts(candidate.save_id or ""),
                candidate.distance or 0,
                *_sort_key_parts(candidate.sampler_id),
            ),
        )[-1], candidates

    return sorted(candidates, key=lambda candidate: _sort_key_parts(candidate.sampler_id))[-1], candidates


def _sort_key_parts(value: str) -> tuple[int, int | str]:
    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


def _convert_prompt_graph(graph: dict[str, Any], image_size: tuple[int, int] | None = None) -> ComfyInfotext | None:
    normalized = {str(node_id): node for node_id, node in graph.items() if isinstance(node, dict)}
    selected, candidates = _choose_sampler_candidate(normalized)
    if not selected:
        return None
    sampler_id = selected.sampler_id

    sampler = normalized[sampler_id]
    inputs = sampler.get("inputs") or {}
    sampler_type = _node_type(sampler)

    positive = _resolve_conditioning_text(normalized, sampler_id, "positive")
    negative = _resolve_conditioning_text(normalized, sampler_id, "negative")
    checkpoint = _resolve_checkpoint(normalized, sampler_id)
    vae = _resolve_first_input(normalized, sampler_id, VAE_TYPES, "vae_name")
    loras = _resolve_loras(normalized, sampler_id)

    width, height = _resolve_size(normalized, sampler_id, image_size)
    seed = _resolve_seed(normalized, sampler_id)
    steps = _resolve_steps(normalized, sampler_id)
    cfg = _resolve_cfg(normalized, sampler_id)
    sampler_name = _resolve_sampler_name(normalized, sampler_id)
    scheduler = _resolve_scheduler(normalized, sampler_id)
    denoise = _resolve_denoise(normalized, sampler_id)
    extra_params = _extra_sampler_params(normalized, sampler_id)
    has_content = any(
        _has_value(value)
        for value in (positive, negative, seed, steps, cfg, sampler_name, scheduler, checkpoint, denoise, vae)
    )
    if not has_content and not loras and not (width and height) and not extra_params:
        return None

    notes = [f"Converted from ComfyUI {sampler_type} node {sampler_id}"]
    if selected.save_id:
        notes.append(f"Selected output node {selected.save_id}")
    if len(candidates) > 1:
        notes.append("Sampler candidates: " + _format_candidates(candidates))
    infotext = _format_infotext(
        positive=positive,
        negative=negative,
        seed=seed,
        steps=steps,
        cfg=cfg,
        sampler=sampler_name,
        scheduler=scheduler,
        size=(width, height),
        checkpoint=checkpoint,
        denoise=denoise,
        vae=vae,
        loras=loras,
        extra_params=extra_params,
        source=f"ComfyUI {sampler_type}",
    )

    return ComfyInfotext(
        infotext=infotext,
        notes=notes,
        sampler_id=sampler_id,
        save_id=selected.save_id,
        candidates=candidates,
    )


def _resolve_text(graph: dict[str, dict[str, Any]], node_id: str | None) -> str:
    if not node_id or node_id not in graph:
        return ""

    node = graph[node_id]
    node_type = _node_type(node)
    inputs = node.get("inputs") or {}

    if node_type in TEXT_TYPES and isinstance(inputs.get("text"), str):
        return inputs["text"]

    text_values: list[str] = []
    for key in ("text", "prompt", "positive", "negative", "string"):
        value = inputs.get(key)
        if isinstance(value, str):
            text_values.append(value)

    for value in inputs.values():
        link = _as_link(value)
        if link and link in graph:
            text = _resolve_text(graph, link)
            if text:
                text_values.append(text)

    return "\n".join(dict.fromkeys(text_values))


def _resolve_conditioning_text(graph: dict[str, dict[str, Any]], sampler_id: str, conditioning_name: str) -> str:
    sampler = graph[sampler_id]
    inputs = sampler.get("inputs") or {}
    direct_text = _resolve_text(graph, _as_link(inputs.get(conditioning_name)))
    if direct_text:
        return direct_text

    if _node_type(sampler) in CUSTOM_SAMPLER_TYPES:
        guider_id = _as_link(inputs.get("guider"))
        if guider_id and guider_id in graph:
            guider_inputs = graph[guider_id].get("inputs") or {}
            text = _resolve_text(graph, _as_link(guider_inputs.get(conditioning_name)))
            if text:
                return text
            if conditioning_name == "positive":
                text = _resolve_text(graph, _as_link(guider_inputs.get("conditioning")))
                if text:
                    return text

    return ""


def _resolve_checkpoint(graph: dict[str, dict[str, Any]], sampler_id: str) -> str | None:
    found = _find_upstream_node(graph, sampler_id, CHECKPOINT_TYPES)
    if found:
        inputs = found[1].get("inputs") or {}
        return _clean_model_name(inputs.get("ckpt_name") or inputs.get("config_name"))

    model_name = _resolve_first_input(graph, sampler_id, {"UNETLoader"}, "unet_name")
    if model_name:
        return _clean_model_name(model_name)

    model_name = _resolve_first_input(graph, sampler_id, {"CheckpointLoaderNF4", "UnetLoaderGGUF"}, "unet_name")
    return _clean_model_name(model_name)


def _resolve_first_input(
    graph: dict[str, dict[str, Any]],
    sampler_id: str,
    node_types: set[str],
    input_name: str,
) -> str | None:
    found = _find_upstream_node(graph, sampler_id, node_types)
    if not found:
        return None
    value = (found[1].get("inputs") or {}).get(input_name)
    return str(value) if value is not None else None


def _resolve_loras(graph: dict[str, dict[str, Any]], sampler_id: str) -> list[tuple[str, Any, Any]]:
    loras: list[tuple[str, Any, Any]] = []
    seen: set[str] = set()
    for _, node in _find_all_upstream_nodes(graph, sampler_id, LORA_TYPES):
        inputs = node.get("inputs") or {}
        name = inputs.get("lora_name")
        if not name or str(name) in seen:
            continue
        seen.add(str(name))
        loras.append((str(name), inputs.get("strength_model"), inputs.get("strength_clip")))
    return loras


def _resolve_size(
    graph: dict[str, dict[str, Any]],
    sampler_id: str,
    image_size: tuple[int, int] | None,
) -> tuple[int | None, int | None]:
    sampler = graph[sampler_id]
    latent_id = _as_link((sampler.get("inputs") or {}).get("latent_image"))
    found = _find_upstream_node(graph, latent_id, LATENT_TYPES)
    if found:
        inputs = found[1].get("inputs") or {}
        width = _to_int(inputs.get("width"))
        height = _to_int(inputs.get("height"))
        if width and height:
            return width, height

    if image_size:
        return image_size
    return None, None


def _resolve_seed(graph: dict[str, dict[str, Any]], sampler_id: str) -> Any:
    inputs = graph[sampler_id].get("inputs") or {}
    for key in ("seed", "noise_seed"):
        if key in inputs:
            return inputs.get(key)

    noise_id = _as_link(inputs.get("noise"))
    found = _find_upstream_node(graph, noise_id, NOISE_TYPES)
    if found:
        found_inputs = found[1].get("inputs") or {}
        for key in ("noise_seed", "seed"):
            if key in found_inputs:
                return found_inputs.get(key)

    return None


def _resolve_steps(graph: dict[str, dict[str, Any]], sampler_id: str) -> Any:
    inputs = graph[sampler_id].get("inputs") or {}
    if "steps" in inputs:
        return inputs.get("steps")

    scheduler_id = _as_link(inputs.get("sigmas"))
    found = _find_upstream_node(graph, scheduler_id, SCHEDULER_TYPES)
    if found:
        return (found[1].get("inputs") or {}).get("steps")

    return None


def _resolve_cfg(graph: dict[str, dict[str, Any]], sampler_id: str) -> Any:
    inputs = graph[sampler_id].get("inputs") or {}
    if "cfg" in inputs:
        return inputs.get("cfg")

    guider_id = _as_link(inputs.get("guider"))
    found = _find_upstream_node(graph, guider_id, GUIDER_TYPES)
    if found:
        return (found[1].get("inputs") or {}).get("cfg")

    return None


def _resolve_sampler_name(graph: dict[str, dict[str, Any]], sampler_id: str) -> Any:
    inputs = graph[sampler_id].get("inputs") or {}
    if "sampler_name" in inputs:
        return inputs.get("sampler_name")

    sampler_select_id = _as_link(inputs.get("sampler"))
    found = _find_upstream_node(graph, sampler_select_id, SAMPLER_SELECT_TYPES)
    if found:
        return (found[1].get("inputs") or {}).get("sampler_name")

    return None


def _resolve_scheduler(graph: dict[str, dict[str, Any]], sampler_id: str) -> Any:
    inputs = graph[sampler_id].get("inputs") or {}
    if "scheduler" in inputs:
        return inputs.get("scheduler")

    scheduler_id = _as_link(inputs.get("sigmas"))
    found = _find_upstream_node(graph, scheduler_id, SCHEDULER_TYPES)
    if found:
        return (found[1].get("inputs") or {}).get("scheduler")

    return None


def _resolve_denoise(graph: dict[str, dict[str, Any]], sampler_id: str) -> Any:
    inputs = graph[sampler_id].get("inputs") or {}
    if "denoise" in inputs:
        return inputs.get("denoise")

    scheduler_id = _as_link(inputs.get("sigmas"))
    found = _find_upstream_node(graph, scheduler_id, SCHEDULER_TYPES)
    if found:
        return (found[1].get("inputs") or {}).get("denoise")

    return None


def _format_infotext(
    *,
    positive: str,
    negative: str,
    seed: Any,
    steps: Any,
    cfg: Any,
    sampler: Any,
    scheduler: Any,
    size: tuple[int | None, int | None],
    checkpoint: str | None,
    denoise: Any,
    vae: str | None,
    loras: list[tuple[str, Any, Any]],
    source: str,
    extra_params: list[tuple[str, Any]] | None = None,
) -> str:
    positive = (positive or "").strip()
    negative = (negative or "").strip()

    lora_prompt = _loras_as_prompt(loras)
    if lora_prompt:
        positive = f"{positive}, {lora_prompt}" if positive else lora_prompt

    lines = [positive, f"Negative prompt: {negative}"]
    params: list[tuple[str, Any]] = [
        ("Steps", steps),
        ("Sampler", sampler),
        ("Schedule type", scheduler),
        ("CFG scale", cfg),
        ("Seed", seed),
    ]

    width, height = size
    if width and height:
        params.append(("Size", f"{width}x{height}"))

    if checkpoint:
        params.append(("Model", checkpoint))

    if denoise is not None and str(denoise) not in {"", "1", "1.0"}:
        params.append(("Denoising strength", denoise))

    if vae:
        params.append(("VAE", vae))

    if loras:
        params.append(("ComfyUI LoRAs", _loras_as_note(loras)))

    params.extend(extra_params or [])
    params.append(("ComfyUI source", source))

    rendered = [f"{key}: {value}" for key, value in params if value is not None and str(value) != ""]
    if rendered:
        lines.append(", ".join(rendered))

    return "\n".join(lines).strip()


def _loras_as_prompt(loras: list[tuple[str, Any, Any]]) -> str:
    rendered = []
    for name, strength_model, _ in loras:
        stem = _clean_lora_name(name)
        strength = strength_model if strength_model is not None else 1
        rendered.append(f"<lora:{stem}:{strength}>")
    return ", ".join(rendered)


def _loras_as_note(loras: list[tuple[str, Any, Any]]) -> str:
    return "; ".join(
        f"{name} model={strength_model if strength_model is not None else 1} clip={strength_clip if strength_clip is not None else 1}"
        for name, strength_model, strength_clip in loras
    )


def _clean_lora_name(name: str) -> str:
    base = os.path.basename(name).replace("\\", "/").split("/")[-1]
    return re.sub(r"\.(safetensors|ckpt|pt|bin)$", "", base, flags=re.IGNORECASE)


def _clean_model_name(value: Any) -> str | None:
    if value is None:
        return None
    name = str(value)
    return re.sub(r"\.(safetensors|ckpt|pt|bin)$", "", name, flags=re.IGNORECASE)


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except Exception:
        return None


def _has_value(value: Any) -> bool:
    return value is not None and str(value).strip() != ""


def _extra_sampler_params(graph: dict[str, dict[str, Any]], sampler_id: str) -> list[tuple[str, Any]]:
    inputs = graph[sampler_id].get("inputs") or {}
    if _node_type(graph[sampler_id]) == "KSamplerAdvanced":
        return _ksampler_advanced_params(inputs)
    if _node_type(graph[sampler_id]) in CUSTOM_SAMPLER_TYPES:
        return _custom_sampler_params(graph, sampler_id)
    return []


def _ksampler_advanced_params(inputs: dict[str, Any]) -> list[tuple[str, Any]]:
    params: list[tuple[str, Any]] = []
    for label, key in (
        ("ComfyUI add noise", "add_noise"),
        ("ComfyUI start at step", "start_at_step"),
        ("ComfyUI end at step", "end_at_step"),
        ("ComfyUI return leftover noise", "return_with_leftover_noise"),
    ):
        value = inputs.get(key)
        if value is not None and str(value) != "":
            params.append((label, value))
    return params


def _custom_sampler_params(graph: dict[str, dict[str, Any]], sampler_id: str) -> list[tuple[str, Any]]:
    params: list[tuple[str, Any]] = []
    inputs = graph[sampler_id].get("inputs") or {}
    guider_id = _as_link(inputs.get("guider"))
    guider = graph.get(guider_id) if guider_id else None
    if guider:
        params.append(("ComfyUI guider", _node_type(guider)))

    noise_id = _as_link(inputs.get("noise"))
    noise = graph.get(noise_id) if noise_id else None
    if noise:
        params.append(("ComfyUI noise", _node_type(noise)))

    scheduler_id = _as_link(inputs.get("sigmas"))
    scheduler = graph.get(scheduler_id) if scheduler_id else None
    if scheduler:
        params.append(("ComfyUI scheduler node", _node_type(scheduler)))

    return params


def _format_candidates(candidates: list[SamplerCandidate]) -> str:
    rendered = []
    for candidate in candidates:
        parts = [f"{candidate.sampler_type} {candidate.sampler_id}"]
        if candidate.save_id:
            parts.append(f"save={candidate.save_id}")
        if candidate.distance is not None:
            parts.append(f"distance={candidate.distance}")
        rendered.append(" ".join(parts))
    return "; ".join(rendered)


def _convert_workflow_graph(workflow: dict[str, Any], image_size: tuple[int, int] | None = None) -> ComfyInfotext | None:
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list):
        return None

    graph = _workflow_to_prompt_like_graph(nodes)
    if not graph:
        return None
    return _convert_prompt_graph(graph, image_size=image_size)


def _workflow_to_prompt_like_graph(nodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    graph: dict[str, dict[str, Any]] = {}
    link_to_source: dict[Any, tuple[str, int]] = {}

    for node in nodes:
        if not isinstance(node, dict):
            continue
        if node.get("id") is None:
            continue
        node_id = str(node.get("id"))
        for output_index, output in enumerate(node.get("outputs") or []):
            if not isinstance(output, dict):
                continue
            for link_id in output.get("links") or []:
                link_to_source[link_id] = (node_id, output_index)

    for node in nodes:
        if not isinstance(node, dict):
            continue
        if node.get("id") is None:
            continue

        node_id = str(node.get("id"))
        node_type = str(node.get("type") or node.get("class_type") or "")
        inputs: dict[str, Any] = {}

        for input_info in node.get("inputs") or []:
            if not isinstance(input_info, dict):
                continue
            name = input_info.get("name")
            link_id = input_info.get("link")
            if name and link_id in link_to_source:
                source_id, source_output = link_to_source[link_id]
                inputs[name] = [source_id, source_output]

        widgets = list(node.get("widgets_values") or [])
        _apply_workflow_widgets(node_type, inputs, widgets)
        graph[node_id] = {"class_type": node_type, "inputs": inputs}

    return graph


def _apply_workflow_widgets(node_type: str, inputs: dict[str, Any], widgets: list[Any]) -> None:
    if node_type == "KSampler" and widgets:
        _apply_seeded_sampler_widgets(
            inputs,
            widgets,
            seed_name="seed",
            seed_index=0,
            names_after_seed=("steps", "cfg", "sampler_name", "scheduler", "denoise"),
        )
    elif node_type == "KSamplerAdvanced" and widgets:
        seed_index = 0
        if str(widgets[0]).lower() in {"enable", "disable"}:
            inputs.setdefault("add_noise", widgets[0])
            seed_index = 1
        _apply_seeded_sampler_widgets(
            inputs,
            widgets,
            seed_name="noise_seed",
            seed_index=seed_index,
            names_after_seed=(
                "steps",
                "cfg",
                "sampler_name",
                "scheduler",
                "start_at_step",
                "end_at_step",
                "return_with_leftover_noise",
            ),
        )
    elif node_type in CHECKPOINT_TYPES and widgets:
        inputs.setdefault("ckpt_name", widgets[0])
    elif node_type in TEXT_TYPES and widgets:
        inputs.setdefault("text", widgets[0])
    elif node_type in NOISE_TYPES and widgets:
        inputs.setdefault("noise_seed", widgets[0])
    elif node_type in GUIDER_TYPES and len(widgets) >= 1:
        inputs.setdefault("cfg", widgets[0])
    elif node_type in SAMPLER_SELECT_TYPES and widgets:
        inputs.setdefault("sampler_name", widgets[0])
    elif node_type in SCHEDULER_TYPES and widgets:
        inputs.setdefault("scheduler", widgets[0])
        if len(widgets) > 1:
            inputs.setdefault("steps", widgets[1])
        if len(widgets) > 2:
            inputs.setdefault("denoise", widgets[2])
    elif node_type in LATENT_TYPES and len(widgets) >= 2:
        inputs.setdefault("width", widgets[0])
        inputs.setdefault("height", widgets[1])
    elif node_type in LORA_TYPES and widgets:
        inputs.setdefault("lora_name", widgets[0])
        if len(widgets) > 1:
            inputs.setdefault("strength_model", widgets[1])
        if len(widgets) > 2:
            inputs.setdefault("strength_clip", widgets[2])
    elif node_type in VAE_TYPES and widgets:
        inputs.setdefault("vae_name", widgets[0])


def _apply_seeded_sampler_widgets(
    inputs: dict[str, Any],
    widgets: list[Any],
    *,
    seed_name: str,
    seed_index: int,
    names_after_seed: tuple[str, ...],
) -> None:
    if len(widgets) <= seed_index:
        return

    inputs.setdefault(seed_name, widgets[seed_index])
    value_index = seed_index + 1
    if len(widgets) > value_index and str(widgets[value_index]).lower() in SEED_CONTROL_VALUES:
        value_index += 1

    for name in names_after_seed:
        if len(widgets) <= value_index:
            break
        inputs.setdefault(name, widgets[value_index])
        value_index += 1
