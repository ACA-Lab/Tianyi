"""Run the author's FLUX ControlNet inpainting pipeline on an editable RGB canvas."""

from pathlib import Path

import torch
from controlnet_flux import FluxControlNetModel
from PIL import Image
from pipeline_flux_controlnet_inpaint import FluxControlNetInpaintingPipeline
from transformer_flux import FluxTransformer2DModel

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device="cuda"):
    base = download_files(**config["base"])
    control = FluxControlNetModel.from_pretrained(
        download_files(**config["controlnet"]), torch_dtype=torch.bfloat16
    )
    transformer = FluxTransformer2DModel.from_pretrained(
        base / "transformer", torch_dtype=torch.bfloat16
    )
    pipe = FluxControlNetInpaintingPipeline.from_pretrained(
        base, controlnet=control, transformer=transformer, torch_dtype=torch.bfloat16
    )
    return pipe.to(device)


@torch.inference_mode()
def edit(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    mask = Image.new("L", image.size, 255)
    result = pipe(
        prompt=request["prompt"],
        control_image=image,
        control_mask=mask,
        generator=torch.Generator(generator_device).manual_seed(request["seed"]),
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
