"""Generate images with Yuzu Lemon Chai Latte v9.5 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.stable_diffusion import load_sd15_single_file

    return load_sd15_single_file(config, device="mlu:0")


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "yuzu_lemon_chai_latte_v9_5/config.json", __doc__)
