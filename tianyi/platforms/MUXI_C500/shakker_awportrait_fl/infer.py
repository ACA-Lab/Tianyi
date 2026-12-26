"""Generate portraits with the full Shakker AWPortrait-FL checkpoint."""

from pathlib import Path

import torch
from diffusers import FluxPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import generate_image, run_cli

CONFIG = Path(__file__).parents[3] / "models/shakker_awportrait_fl/config.json"


def load_pipeline(config):
    source = snapshot_download(**config["checkpoint"])
    pipe = FluxPipeline.from_pretrained(
        source, torch_dtype=torch.bfloat16, local_files_only=True
    )
    return pipe.to("cuda:0")


def generate(pipe, prompt, **sampling):
    sampling.update(width=768, num_inference_steps=24)
    return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__, generate=generate)
