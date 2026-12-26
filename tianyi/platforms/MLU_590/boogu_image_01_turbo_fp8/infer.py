"""Generate images from the original Boogu Turbo FP8 weights on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.boogu_image import install_complex_rotary, prepare_runtime

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/boogu_image_01_turbo_fp8/config.json"
)


def load_pipeline(config):
    prepare_runtime(fp8=True)
    install_complex_rotary()

    from tianyi.models.boogu_image_01_turbo_fp8.infer import (
        load_pipeline as load_checkpoint,
    )

    return load_checkpoint(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
