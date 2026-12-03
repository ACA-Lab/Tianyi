"""Remove illumination from an image with StableDelight's YOSO predictor."""

from pathlib import Path

import torch
from hubconf import Predictor
from PIL import Image
from stabledelight.system.pipeline_yoso_delight import YosoDelightPipeline

from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = YosoDelightPipeline.from_pretrained(
        **config["checkpoint"],
        torch_dtype=torch.float16,
        variant="fp16",
        t_start=0,
        safety_checker=None,
        trust_remote_code=True,
    ).to("cuda")
    return Predictor(pipe)


@torch.inference_mode()
def edit(predictor, request, sampling):
    torch.manual_seed(request["seed"])
    torch.cuda.manual_seed_all(request["seed"])
    with Image.open(request["image"]) as original:
        diffuse = predictor(original.convert("RGB"), **sampling)
    output = Path(request["output"])
    output.parent.mkdir(exist_ok=True, parents=True)
    diffuse.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
