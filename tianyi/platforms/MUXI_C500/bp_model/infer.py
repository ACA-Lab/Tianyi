"""Generate images with BPModel using the penultimate CLIP layer."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.bp_model import infer as reference
from tianyi.models.text_to_image import generate_image, run_cli

if __name__ == "__main__":
    torch.set_num_threads(4)
    run_cli(
        reference.load_pipeline,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
        generate=partial(generate_image, clip_skip=1),
    )
