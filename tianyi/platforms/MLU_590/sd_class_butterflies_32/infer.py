"""Generate images with SD Class Butterflies 32 on MLU590."""

from pathlib import Path

from tianyi.models.sd_class_butterflies_32 import infer
from tianyi.models.unconditional_ddpm import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(
        Path(infer.__file__).with_name("config.json"),
        device="mlu:0",
        generator_device="mlu:0",
    )
