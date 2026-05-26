from pathlib import Path
import importlib.util
import json
import sys
import types
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from comfyui_pnginfo.parser import convert_info_to_infotext
from comfyui_pnginfo.metadata import extract_comfy_metadata, metadata_to_json


class ComfyPngInfoParserTests(unittest.TestCase):
    def test_converts_standard_prompt_graph(self):
        prompt = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "model.safetensors"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "masterpiece, 1girl", "clip": ["1", 1]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "low quality", "clip": ["1", 1]}},
            "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
            "5": {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": ["1", 0],
                    "clip": ["1", 1],
                    "lora_name": "styles/example_lora.safetensors",
                    "strength_model": 0.8,
                    "strength_clip": 0.7,
                },
            },
            "6": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["5", 0],
                    "positive": ["2", 0],
                    "negative": ["3", 0],
                    "latent_image": ["4", 0],
                    "seed": 123,
                    "steps": 30,
                    "cfg": 4.5,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": 1.0,
                },
            },
            "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
            "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "ComfyUI"}},
        }

        converted = convert_info_to_infotext({"prompt": json.dumps(prompt)}, image_size=(832, 1216))

        self.assertIsNotNone(converted)
        text = converted.infotext
        self.assertIn("masterpiece, 1girl", text)
        self.assertIn("<lora:example_lora:0.8>", text)
        self.assertIn("Negative prompt: low quality", text)
        self.assertIn("Steps: 30", text)
        self.assertIn("Sampler: euler", text)
        self.assertIn("Schedule type: normal", text)
        self.assertIn("CFG scale: 4.5", text)
        self.assertIn("Seed: 123", text)
        self.assertIn("Size: 832x1216", text)
        self.assertIn("Model: model", text)
        self.assertIn("ComfyUI LoRAs:", text)

    def test_selects_last_save_image_path_when_multiple_outputs_exist(self):
        prompt = {
            "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "first output"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "second output"}},
            "3": {"class_type": "KSampler", "inputs": {"positive": ["1", 0], "seed": 111, "steps": 10}},
            "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0]}},
            "5": {"class_type": "KSampler", "inputs": {"positive": ["2", 0], "seed": 222, "steps": 20}},
            "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0]}},
        }

        converted = convert_info_to_infotext({"prompt": prompt})

        self.assertIsNotNone(converted)
        self.assertEqual(converted.sampler_id, "5")
        self.assertEqual(converted.save_id, "6")
        self.assertIn("second output", converted.infotext)
        self.assertIn("Seed: 222", converted.infotext)
        self.assertEqual(len(converted.candidates), 2)
        self.assertIn("Sampler candidates:", "\n".join(converted.notes))

    def test_converts_workflow_ksampler_advanced_widgets(self):
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "CheckpointLoaderSimple",
                    "widgets_values": ["waiNSFWIllustrious_v140.safetensors"],
                    "outputs": [
                        {"name": "MODEL", "links": [11]},
                        {"name": "CLIP", "links": [12, 13]},
                        {"name": "VAE", "links": [14]},
                    ],
                },
                {
                    "id": 2,
                    "type": "CLIPTextEncode",
                    "widgets_values": ["anime style, clean lineart"],
                    "inputs": [{"name": "clip", "link": 12}],
                    "outputs": [{"name": "CONDITIONING", "links": [21]}],
                },
                {
                    "id": 3,
                    "type": "CLIPTextEncode",
                    "widgets_values": ["lowres, bad anatomy"],
                    "inputs": [{"name": "clip", "link": 13}],
                    "outputs": [{"name": "CONDITIONING", "links": [22]}],
                },
                {
                    "id": 4,
                    "type": "EmptyLatentImage",
                    "widgets_values": [768, 1024, 1],
                    "outputs": [{"name": "LATENT", "links": [31]}],
                },
                {
                    "id": 5,
                    "type": "KSamplerAdvanced",
                    "widgets_values": ["enable", 987654321, "randomize", 22, 6.5, "dpmpp_2m", "karras", 2, 20, "disable"],
                    "inputs": [
                        {"name": "model", "link": 11},
                        {"name": "positive", "link": 21},
                        {"name": "negative", "link": 22},
                        {"name": "latent_image", "link": 31},
                    ],
                    "outputs": [{"name": "LATENT", "links": [41]}],
                },
                {
                    "id": 6,
                    "type": "VAEDecode",
                    "inputs": [{"name": "samples", "link": 41}, {"name": "vae", "link": 14}],
                    "outputs": [{"name": "IMAGE", "links": [51]}],
                },
                {
                    "id": 7,
                    "type": "SaveImage",
                    "inputs": [{"name": "images", "link": 51}],
                },
            ]
        }

        converted = convert_info_to_infotext({"workflow": json.dumps(workflow)})

        self.assertIsNotNone(converted)
        text = converted.infotext
        self.assertIn("anime style, clean lineart", text)
        self.assertIn("Negative prompt: lowres, bad anatomy", text)
        self.assertIn("Steps: 22", text)
        self.assertIn("Sampler: dpmpp_2m", text)
        self.assertIn("Schedule type: karras", text)
        self.assertIn("CFG scale: 6.5", text)
        self.assertIn("Seed: 987654321", text)
        self.assertIn("Size: 768x1024", text)
        self.assertIn("Model: waiNSFWIllustrious_v140", text)
        self.assertIn("ComfyUI add noise: enable", text)
        self.assertIn("ComfyUI start at step: 2", text)
        self.assertIn("ComfyUI end at step: 20", text)
        self.assertIn("ComfyUI return leftover noise: disable", text)
        self.assertNotIn("Denoising strength: 20", text)

    def test_converts_sampler_custom_advanced_graph(self):
        prompt = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-dev.safetensors"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "custom sampler positive"}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "custom sampler negative"}},
            "4": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "cfg": 3.5}},
            "5": {"class_type": "RandomNoise", "inputs": {"noise_seed": 444}},
            "6": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
            "7": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": 28, "denoise": 0.85}},
            "8": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024}},
            "9": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["5", 0],
                    "guider": ["4", 0],
                    "sampler": ["6", 0],
                    "sigmas": ["7", 0],
                    "latent_image": ["8", 0],
                },
            },
            "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0]}},
        }

        converted = convert_info_to_infotext({"prompt": prompt})

        self.assertIsNotNone(converted)
        text = converted.infotext
        self.assertIn("custom sampler positive", text)
        self.assertIn("Negative prompt: custom sampler negative", text)
        self.assertIn("Steps: 28", text)
        self.assertIn("Sampler: euler", text)
        self.assertIn("Schedule type: simple", text)
        self.assertIn("CFG scale: 3.5", text)
        self.assertIn("Seed: 444", text)
        self.assertIn("Size: 1024x1024", text)
        self.assertIn("Model: flux1-dev", text)
        self.assertIn("Denoising strength: 0.85", text)
        self.assertIn("ComfyUI guider: CFGGuider", text)

    def test_returns_none_without_comfy_metadata(self):
        self.assertIsNone(convert_info_to_infotext({"parameters": "already a1111"}))

    def test_returns_none_for_malformed_json(self):
        self.assertIsNone(convert_info_to_infotext({"prompt": "{not json", "workflow": ""}))

    def test_malformed_workflow_nodes_do_not_crash(self):
        workflow = {"nodes": [{"id": 1, "type": "KSampler", "outputs": [None], "inputs": [None], "widgets_values": []}]}

        self.assertIsNone(convert_info_to_infotext({"workflow": json.dumps(workflow)}))


class ComfyPngInfoMetadataTests(unittest.TestCase):
    def test_extracts_metadata_as_json_ready_dict(self):
        prompt = {
            "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "json export"}},
            "2": {"class_type": "KSampler", "inputs": {"positive": ["1", 0], "seed": 99, "steps": 8}},
        }
        image = types.SimpleNamespace(info={"prompt": json.dumps(prompt), "workflow": json.dumps({"nodes": []})}, width=320, height=512)

        metadata = extract_comfy_metadata(image)
        json_text = metadata_to_json(metadata)

        self.assertTrue(metadata["has_comfy_metadata"])
        self.assertEqual(metadata["prompt"], prompt)
        self.assertIn("json export", metadata["a1111_infotext"])
        self.assertIn('"selected_sampler"', json_text)
        self.assertIn('"prompt"', json_text)


class ComfyPngInfoHookTests(unittest.TestCase):
    def test_existing_a1111_parameters_win(self):
        module, images_module, _ = self._load_script(lambda image: ("existing parameters", {"parameters": "existing parameters"}))
        try:
            image = types.SimpleNamespace(info={"prompt": "{}"}, width=64, height=64)

            geninfo, items = images_module.read_info_from_image(image)

            self.assertEqual(geninfo, "existing parameters")
            self.assertEqual(items["parameters"], "existing parameters")
        finally:
            module.uninstall_patch()

    def test_patch_converts_comfy_metadata_and_unloads(self):
        original_reader = lambda image: (None, {})
        module, images_module, callbacks = self._load_script(original_reader)
        prompt = {
            "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "portrait"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry"}},
            "3": {"class_type": "KSampler", "inputs": {"positive": ["1", 0], "negative": ["2", 0], "seed": 7, "steps": 12}},
        }
        try:
            image = types.SimpleNamespace(info={"prompt": json.dumps(prompt)}, width=512, height=768)

            geninfo, items = images_module.read_info_from_image(image)

            self.assertIn("portrait", geninfo)
            self.assertIn("Seed: 7", geninfo)
            self.assertIn("ComfyUI PNG Info", items)
            callbacks["unload"][0]()
            self.assertIs(images_module.read_info_from_image, original_reader)
        finally:
            module.uninstall_patch()

    def _load_script(self, original_reader):
        old_modules = {
            name: sys.modules.get(name)
            for name in (
                "modules",
                "modules.images",
                "modules.script_callbacks",
                "modules.call_queue",
                "gradio",
            )
        }
        callbacks = {"unload": [], "ui": []}
        modules_package = types.ModuleType("modules")
        images_module = types.ModuleType("modules.images")
        script_callbacks_module = types.ModuleType("modules.script_callbacks")
        call_queue_module = types.ModuleType("modules.call_queue")
        gradio_module = types.ModuleType("gradio")
        images_module.read_info_from_image = original_reader
        script_callbacks_module.on_script_unloaded = lambda callback, name=None: callbacks["unload"].append(callback)
        script_callbacks_module.on_ui_tabs = lambda callback, name=None: callbacks["ui"].append(callback)
        call_queue_module.wrap_gradio_call_no_job = lambda fn: fn
        gradio_module.Blocks = _FakeGradioContext
        gradio_module.Row = _FakeGradioContext
        gradio_module.Column = _FakeGradioContext
        gradio_module.Image = _fake_gradio_component
        gradio_module.Button = _fake_gradio_component
        gradio_module.File = _fake_gradio_component
        gradio_module.HTML = _fake_gradio_component
        gradio_module.Textbox = _fake_gradio_component
        gradio_module.Code = _fake_gradio_component
        modules_package.images = images_module
        modules_package.script_callbacks = script_callbacks_module
        modules_package.call_queue = call_queue_module
        sys.modules["modules"] = modules_package
        sys.modules["modules.images"] = images_module
        sys.modules["modules.script_callbacks"] = script_callbacks_module
        sys.modules["modules.call_queue"] = call_queue_module
        sys.modules["gradio"] = gradio_module

        module_name = "comfyui_pnginfo_script_under_test"
        sys.modules.pop(module_name, None)
        spec = importlib.util.spec_from_file_location(module_name, ROOT / "scripts" / "comfyui_pnginfo.py")
        module = importlib.util.module_from_spec(spec)
        try:
            assert spec.loader is not None
            spec.loader.exec_module(module)
        finally:
            for name, old_module in old_modules.items():
                if old_module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = old_module

        return module, images_module, callbacks


class _FakeGradioContext:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeGradioComponent:
    def __init__(self, *args, **kwargs):
        pass

    def click(self, *args, **kwargs):
        return None

    def change(self, *args, **kwargs):
        return None


def _fake_gradio_component(*args, **kwargs):
    return _FakeGradioComponent()


if __name__ == "__main__":
    unittest.main()
