"""Generate SDXL images from photographs and text with MistoLine on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.controlnet import configure

CONFIG = Path(__file__).resolve().parents[3] / "models/mistoline_sdxl/config.json"


def main():
    configure()
    from tianyi.models.mistoline_sdxl.infer import generate, load_pipeline

    torch.set_num_threads(4)
    run_cli(partial(load_pipeline, offload_device="mlu:0"), generate, CONFIG, __doc__)


if __name__ == "__main__":
    main()
