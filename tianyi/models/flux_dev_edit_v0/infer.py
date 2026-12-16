"""Edit an RGB reference with the undistilled FLUX.1 control transformer."""

from pathlib import Path

import torch
from diffusers import FluxControlPipeline, FluxTransformer2DModel
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    torch.set_num_threads(8)
    weights = config["transformer"]
    transformer = FluxTransformer2DModel.from_pretrained(
        weights["repo_id"], revision=weights["revision"], torch_dtype=torch.bfloat16
    )
    pipe = FluxControlPipeline.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        transformer=transformer,
        torch_dtype=torch.bfloat16,
    )
    pipe.enable_model_cpu_offload(device=device)
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    result = pipe(
        prompt=request["prompt"],
        control_image=image,
        width=image.width,
        height=image.height,
        generator=torch.Generator("cpu").manual_seed(request["seed"]),
        **sampling,
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
