# ComfyUI PNG Info for Forge Neo

Read ComfyUI-generated PNG metadata inside Forge Neo / AUTOMATIC1111 WebUI.

ComfyUI PNGs usually store graph metadata under `prompt` and `workflow` PNG text
chunks instead of the A1111 `parameters` chunk. This extension hooks Forge's
existing PNG Info reader and converts common ComfyUI sampler graphs into an
A1111-style infotext string, so the built-in PNG Info page and "Send to" buttons
can reuse the prompt, negative prompt, seed, steps, CFG, sampler, scheduler,
size, checkpoint, and LoRA hints when they can be inferred.

## Features

- Reads ComfyUI `prompt` and `workflow` PNG metadata in Forge Neo.
- Converts common ComfyUI graphs into A1111-style generation parameters.
- Keeps Forge Neo's built-in PNG Info and "Send to" flows working.
- Adds a dedicated **ComfyUI PNG Info** tab for JSON extraction.
- Exports the embedded ComfyUI prompt/workflow metadata as a downloadable JSON
  file.
- Preserves raw metadata in PNG Info for audit and manual review.
- Handles common multi-sampler and multi-output graphs by selecting the sampler
  upstream of the last SaveImage-like output node and listing candidate samplers
  in the conversion notes.

## Supported Metadata

The extension reads these PNG text chunks:

- `parameters`: existing A1111 metadata, always preserved and never overwritten.
- `prompt`: ComfyUI API prompt graph JSON.
- `workflow`: ComfyUI visual workflow JSON.

If `parameters` already exists, Forge Neo's original value wins. ComfyUI
conversion only runs when no A1111 infotext is present.

## Supported Nodes

The converter is best-effort and currently understands common nodes including:

- Samplers: `KSampler`, `KSamplerAdvanced`, `SamplerCustom`,
  `SamplerCustomAdvanced`
- Checkpoints and model loaders: `CheckpointLoader`, `CheckpointLoaderSimple`,
  `CheckpointLoaderSimpleWithNoiseSelect`, `UNETLoader`
- Text encoders: `CLIPTextEncode`, `CLIPTextEncodeSDXL`,
  `CLIPTextEncodeSDXLRefiner`
- Latents: `EmptyLatentImage`, `EmptySD3LatentImage`,
  `EmptyHunyuanLatentVideo`, `EmptyLatentVideo`
- LoRAs: `LoraLoader`, `LoraLoaderModelOnly`
- Advanced sampler chains: `RandomNoise`, `DisableNoise`, `CFGGuider`,
  `BasicGuider`, `BasicCFGGuider`, `KSamplerSelect`, `BasicScheduler`
- VAE loader: `VAELoader`

## Installation

Clone this repository into Forge Neo's `extensions` directory:

```bash
cd /path/to/sd-webui-forge-neo/extensions
git clone https://github.com/Rivulet138/sd-webui-comfyui-pnginfo.git
```

Restart Forge Neo after installation.

## Usage

### Built-in PNG Info

Open Forge Neo's **PNG Info** tab and upload a ComfyUI-generated PNG. If the
image contains ComfyUI metadata and no A1111 `parameters` chunk, the extension
will show converted A1111-style generation parameters. The normal "Send to"
buttons can then reuse the converted prompt and settings.

### JSON Workflow Export

The extension also adds a Forge Neo tab named **ComfyUI PNG Info**. Upload a
ComfyUI PNG there to extract the embedded `prompt` and `workflow` JSON, preview
the converted A1111-style parameters, and download a `.json` file containing the
raw workflow/prompt plus conversion notes and sampler selection details.

## Multi-Sampler Selection

For graphs with multiple sampler or SaveImage nodes, the converter prefers the
sampler upstream of the last SaveImage-like output node and records every
candidate sampler in the conversion notes. It also understands common advanced
sampling chains that use `SamplerCustomAdvanced`, `RandomNoise`, `CFGGuider`,
`KSamplerSelect`, and `BasicScheduler`.

## Limitations

This is a best-effort compatibility shim, not a full ComfyUI workflow replayer.
Custom nodes and unusual multi-sampler graphs may still need manual review. The
raw ComfyUI metadata remains visible in PNG Info for auditability.

The extension reads workflow metadata embedded in the PNG. It does not infer a
ComfyUI workflow from image pixels.

## Development

Run the local tests from the Forge Neo root:

```bash
python -m unittest discover -s extensions/sd-webui-comfyui-pnginfo/tests -v
python -m compileall extensions/sd-webui-comfyui-pnginfo
```
