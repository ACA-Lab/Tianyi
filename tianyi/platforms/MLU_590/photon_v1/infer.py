"""Generate images with Photon v1 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.sd_initial_noise import generate_with_cuda_noise

CONFIG = Path(__file__).resolve().parents[3] / "models/photon_v1/config.json"


def main():
    for module in (
        "apex",
        "bitsandbytes",
        "deepspeed",
        "transformer_engine",
        "xformers",
    ):
        sys.modules[module] = None

    from tianyi.models.photon_v1.infer import load_pipeline

    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        CONFIG,
        __doc__,
        generate=generate_with_cuda_noise,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
