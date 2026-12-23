"""Generate a 1024 × 1024 image with SDXL Base and Refiner 0.9 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/sdxl_refiner_0_9/config.json"


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.sdxl_refiner_0_9.infer import load_pipeline as load_sdxl

    pipeline = load_sdxl(config, device="mlu:0")
    for stage in pipeline.args:
        use_centered_group_norm(stage.unet)
        use_centered_group_norm(stage.vae)
    return pipeline


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
