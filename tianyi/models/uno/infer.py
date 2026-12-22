"""Generate an image conditioned on a reference using the author’s UNO pipeline."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.uno_uso import set_checkpoint_paths


def load_pipeline(config, *, device="cuda:0"):
    set_checkpoint_paths(hf_hub_download(**config["adapter"]))
    from uno.flux.pipeline import UNOPipeline

    return UNOPipeline(
        "flux-dev", torch.device(device), offload=True, only_lora=True, lora_rank=512
    )


def generate(pipeline, request, sampling):
    from uno.flux.pipeline import preprocess_ref

    with Image.open(request["image"]) as source:
        reference = preprocess_ref(source, 512)
    image = pipeline(
        prompt=request["prompt"], seed=request["seed"], ref_imgs=[reference], **sampling
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
