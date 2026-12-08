"""Remove illumination from an image with StableDelight's YOSO predictor."""

from functools import partial
from pathlib import Path

import torch
from hubconf import Predictor
from PIL import Image
from stabledelight.system.pipeline_yoso_delight import YosoDelightPipeline

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    torch.set_num_threads(4)
    pipe = YosoDelightPipeline.from_pretrained(
        **config["checkpoint"],
        torch_dtype=torch.float16,
        variant="fp16",
        t_start=0,
        safety_checker=None,
        trust_remote_code=True,
    ).to(device)
    return Predictor(pipe)


@torch.inference_mode()
def edit(predictor, request, sampling, *, device="cuda"):
    torch.manual_seed(request["seed"])
    torch.get_device_module(device).manual_seed_all(request["seed"])
    with Image.open(request["image"]) as original:
        diffuse = predictor(original.convert("RGB"), **sampling)
    output = Path(request["output"])
    output.parent.mkdir(exist_ok=True, parents=True)
    diffuse.save(output)


def main(device="cuda"):
    run_cli(
        partial(load_pipeline, device=device),
        partial(edit, device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
