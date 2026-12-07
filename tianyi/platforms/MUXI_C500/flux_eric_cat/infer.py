"""Generate images with the FLUX Eric Cat LoRA on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.flux_eric_cat import infer
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    return infer.load_pipeline({**config, "cpu_offload": True})


if __name__ == "__main__":
    torch.set_num_threads(4)
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
