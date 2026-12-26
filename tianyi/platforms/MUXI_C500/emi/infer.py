"""Generate images with Emi's Euler ancestral sampler on MetaX C500."""

import json
from pathlib import Path

import torch
from diffusers import EulerAncestralDiscreteScheduler

from tianyi.models.emi import infer
from tianyi.models.text_to_image import run_cli


def load_pipeline(_config):
    base = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    pipe = infer.load_pipeline(base)
    checkpoint = base["checkpoint"]
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_pretrained(
        checkpoint["repo_id"],
        revision=checkpoint["revision"],
        subfolder="scheduler",
        local_files_only=True,
    )
    return pipe


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
