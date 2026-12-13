"""Generate images with the four-step Z-Image Fun Distill LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.update(
        deepspeed=None, xformers=None, transformer_engine=None, bitsandbytes=None
    )
    from tianyi.models.z_image_fun_distill_4step.infer import load_pipeline
    from tianyi.platforms.MLU_590.z_image_rope import install

    set_precision()
    install()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/z_image_fun_distill_4step/config.json"
    )
    run_cli(partial(load_pipeline, device="mlu:0"), config, __doc__)
