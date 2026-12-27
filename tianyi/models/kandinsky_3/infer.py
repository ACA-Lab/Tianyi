"""Generate images with Kandinsky 3."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DDPMScheduler, Kandinsky3Pipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    pipe = Kandinsky3Pipeline.from_pretrained(
        snapshot, variant="fp16", torch_dtype=torch.float16, local_files_only=True
    )
    pipe.to(dtype=torch.float16)
    pipe.scheduler = DDPMScheduler.from_config(config["scheduler"])
    return pipe.to(device)


def main(*, device="cuda:0"):
    run_cli(
        partial(load_pipeline, device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
