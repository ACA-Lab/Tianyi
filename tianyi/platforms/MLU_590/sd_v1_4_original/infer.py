"""Generate 512 × 512 images with Stable Diffusion v1.4 Original on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sd_philox import generate

if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.sd_v1_4_original.infer import load_pipeline

    config = Path(__file__).resolve().parents[3] / "models/sd_v1_4_original/config.json"
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        config,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
