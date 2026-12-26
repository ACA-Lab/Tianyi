"""Generate the SD 1.5 Diffusers reference images on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/qai_sd15_cuda/config.json"


def main():
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.qai_sd15_cuda.infer import load_pipeline

    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
