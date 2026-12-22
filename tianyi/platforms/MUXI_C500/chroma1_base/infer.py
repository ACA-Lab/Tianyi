"""Generate images with Chroma1 Base on a single MetaX C500."""

from pathlib import Path

import torch
from diffusers import ChromaPipeline, FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download

from tianyi.models.chroma1_base import infer


def load_pipeline(config):
    pipe = ChromaPipeline.from_pretrained(
        snapshot_download(**config["checkpoint"]),
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(**config["scheduler"])
    return pipe.to("cuda")


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
