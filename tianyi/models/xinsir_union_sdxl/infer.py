"""Generate from a depth map using the six-mode Xinsir SDXL ControlNet Union."""

from pathlib import Path

import torch
from diffusers import (
    ControlNetUnionModel,
    DPMSolverMultistepScheduler,
    StableDiffusionXLControlNetUnionPipeline,
)
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_dpm_pipeline(config, *, device=None):
    net = ControlNetUnionModel.from_pretrained(
        **config["controlnet"], torch_dtype=torch.float16, use_safetensors=True
    )
    pipe = StableDiffusionXLControlNetUnionPipeline.from_pretrained(
        **config["base"], controlnet=net, torch_dtype=torch.float16
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    if device is None:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe


@torch.inference_mode()
def generate_from_map(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        depth = source.convert("RGB").resize(
            (sampling["width"], sampling["height"]), Image.Resampling.LANCZOS
        )
    result = pipe(
        prompt=request["prompt"],
        control_image=[depth],
        control_mode=[1],
        generator=torch.Generator(device="cpu").manual_seed(request["seed"]),
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


if __name__ == "__main__":
    run_cli(
        load_dpm_pipeline,
        generate_from_map,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
