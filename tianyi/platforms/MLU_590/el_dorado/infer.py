"""Generate an El Dorado image on MLU590."""

from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.el_dorado.infer import load_pipeline as load_el_dorado

    torch.set_num_threads(4)
    return load_el_dorado(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/el_dorado/config.json",
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
