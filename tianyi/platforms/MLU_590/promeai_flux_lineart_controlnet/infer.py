"""Generate FLUX images from line maps on MLU590."""

from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.controlnet import configure


def load_model(config):
    from tianyi.models.flux_controlnet import load_controlnet, load_pipeline

    torch.set_num_threads(4)
    controlnet = load_controlnet(config["controlnet"])
    return load_pipeline(controlnet, offload_device="mlu:0")


def main():
    configure()
    from tianyi.models.promeai_flux_lineart_controlnet.infer import generate

    config = (
        Path(__file__).resolve().parents[3]
        / "models/promeai_flux_lineart_controlnet/config.json"
    )
    run_cli(load_model, generate, config, __doc__)


if __name__ == "__main__":
    main()
