"""Edit images with FLUX.1 Kontext Dev."""

from pathlib import Path

import torch
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import load_base


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = load_base()
    pipe.enable_model_cpu_offload()
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    generator = torch.Generator("cpu").manual_seed(request["seed"])
    result = pipe(
        prompt=request["prompt"], image=image, generator=generator, **sampling
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
