"""Separate an image into four RGBA layers with Qwen-Image-Layered FP8 on MLU590."""

import argparse
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from accelerate import cpu_offload, init_empty_weights
from diffusers import QwenImageLayeredPipeline, QwenImageTransformer2DModel
from diffusers.hooks import apply_group_offloading
from diffusers.pipelines.qwenimage import pipeline_qwenimage_layered
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from safetensors.torch import load_file

from tianyi.models.qwen_image_layering import decompose
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/qwen_image_layered_fp8/config.json"
)


class LayeredPipeline(QwenImageLayeredPipeline):
    @property
    def _execution_device(self):
        return torch.device("mlu:0")


def load_pipeline():
    set_precision()
    config = json.loads(CONFIG.read_text())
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
    device = torch.device("mlu:0")
    apply_group_offloading(
        pipe.transformer,
        onload_device=device,
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=1,
        use_stream=True,
        record_stream=True,
    )
    torch.mlu.set_per_process_memory_fraction(0.68, 0)
    pipe.text_encoder.to(device)
    cpu_offload(pipe.vae, execution_device=device)
    return pipe, config["sampling"]


def layer_noise(randn, shape, *, generator, **kwargs):
    native = randn(shape, generator=generator, **kwargs)
    noise = normal_noise(generator.initial_seed(), 0, native.numel())
    return torch.from_numpy(noise).reshape(shape).to(native.dtype).to(native.device)


def split_layers(pipe, sampling, image, seed, output):
    draw = partial(layer_noise, pipeline_qwenimage_layered.randn_tensor)
    with patch.object(pipeline_qwenimage_layered, "randn_tensor", draw):
        decompose(pipe, sampling, image, seed, output, device="mlu:0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    pipeline, settings = load_pipeline()
    with Image.open(args.image) as source:
        split_layers(pipeline, settings, source, args.seed, args.output_dir)
