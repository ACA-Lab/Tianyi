"""Use EcomXL ControlNet to edit a background and composite the original foreground."""

from functools import partial
from pathlib import Path

import numpy as np
import torch
from diffusers import (
    ControlNetModel,
    DDPMScheduler,
    StableDiffusionXLControlNetPipeline,
)
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files
from tianyi.models.rmbg2_masks.prepare import mask_path


def load_pipeline(config, device="cuda:0"):
    torch.set_num_threads(4)
    controlnet = ControlNetModel.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        download_files(**config["base"]),
        controlnet=controlnet,
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to(device)
    pipe.scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling, generator_device="cuda:0"):
    size = (sampling["width"], sampling["height"])
    with Image.open(request["image"]) as source, Image.open(mask_path(request)) as mask:
        image = source.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        background = mask.convert("L").resize(size, Image.Resampling.NEAREST)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    pixels[np.asarray(background) > 127] = -1.0
    condition = torch.from_numpy(pixels[None].transpose(0, 3, 1, 2))
    generated = (
        pipe(
            prompt=request["prompt"],
            image=condition,
            generator=torch.Generator(generator_device).manual_seed(request["seed"]),
            **sampling,
        )
        .images[0]
        .convert("RGB")
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.composite(generated, image, background).save(output)


def main(device="cuda:0"):
    run_cli(
        partial(load_pipeline, device=device),
        partial(edit, generator_device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
