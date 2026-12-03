"""Decompose an image into four RGBA layers with Qwen-Image-Layered FP8."""

import argparse
import json
from pathlib import Path

import torch
from accelerate import cpu_offload, init_empty_weights
from diffusers import QwenImageLayeredPipeline, QwenImageTransformer2DModel
from diffusers.hooks import apply_group_offloading
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from safetensors.torch import load_file


class LayeredPipeline(QwenImageLayeredPipeline):
    @property
    def _execution_device(self):
        return torch.device("cuda:0")


def load_pipeline():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = Path(snapshot_download(**config["base"]))
    raw = load_file(hf_hub_download(**config["checkpoint"]), device="cpu")
    with init_empty_weights():
        options = QwenImageTransformer2DModel.load_config(base / "transformer")
        transformer = QwenImageTransformer2DModel.from_config(options)
    state = {name: weight.to(torch.bfloat16) for name, weight in raw.items()}
    del raw
    transformer.load_state_dict(state, strict=True, assign=True)
    del state
    pipe = LayeredPipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    device = torch.device("cuda:0")
    apply_group_offloading(
        pipe.transformer,
        onload_device=device,
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=1,
        use_stream=True,
        record_stream=True,
    )
    torch.cuda.set_per_process_memory_fraction(0.68, 0)
    pipe.text_encoder.to(device)
    cpu_offload(pipe.vae, execution_device=device)
    return pipe, config["sampling"]


@torch.inference_mode()
def decompose(pipe, sampling, image, seed, output):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    layers = pipe(image=image.convert("RGBA"), generator=generator, **sampling).images[
        0
    ]
    if len(layers) != sampling["layers"]:
        raise ValueError(
            f"Expected {sampling['layers']} RGBA layers, got {len(layers)}"
        )
    output.mkdir(parents=True, exist_ok=True)
    for index, layer in enumerate(layers):
        layer.convert("RGBA").save(output / f"layer_{index:02d}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    pipeline, settings = load_pipeline()
    with Image.open(args.image) as source:
        decompose(pipeline, settings, source, args.seed, args.output_dir)
