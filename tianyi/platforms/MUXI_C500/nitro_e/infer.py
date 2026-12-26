"""Generate images with Nitro-E on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.nitro_e import infer as reference
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(reference.load_pipeline, vae_device_map={"": torch.device("cuda:0")}),
        Path(reference.__file__).with_name("config.json"),
        __doc__,
    )
