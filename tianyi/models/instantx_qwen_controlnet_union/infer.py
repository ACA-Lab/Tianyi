"""Generate images from a caption and control image with the InstantX Qwen Union ControlNet."""

from pathlib import Path

import torch
from diffusers import QwenImageControlNetModel, QwenImageControlNetPipeline
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, device=None):
    controlnet = QwenImageControlNetModel.from_pretrained(
        config["controlnet"]["repo_id"],
        revision=config["controlnet"]["revision"],
        torch_dtype=torch.bfloat16,
    )
    pipe = QwenImageControlNetPipeline.from_pretrained(
        download_files(**config["base"]),
        controlnet=controlnet,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.enable_sequential_cpu_offload(device=device)
    return pipe


@torch.inference_mode()
def generate(pipe, request, sampling):
    size = (sampling["width"], sampling["height"])
    with Image.open(request["image"]) as source:
        condition = source.convert("RGB").resize(size, Image.Resampling.NEAREST)
    generator = torch.Generator("cpu").manual_seed(request["seed"])
    image = pipe(
        prompt=request["prompt"],
        control_image=condition,
        generator=generator,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
