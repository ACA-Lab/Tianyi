"""Generate images with the Qinglong Detailed Eyes LoRA on MLU590."""

import os
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/qinglong_detailed_eyes/config.json"
)


def load_pipeline(config):
    os.environ["TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT"] = "0"

    from tianyi.models.qinglong_detailed_eyes.infer import (
        load_pipeline as load_checkpoint,
    )
    from tianyi.platforms.MLU_590.precision import set_precision
    from tianyi.platforms.MLU_590.z_image_rope import install_complex_cpu

    set_precision()
    install_complex_cpu()
    return load_checkpoint(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
