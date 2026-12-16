"""Generate illustrated backgrounds with Min Illust on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/min_illust_background_diffusion/config.json"
)


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.stable_diffusion import load_sd15_single_file
    from tianyi.platforms.MLU_590.group_norm import use_fp32_group_norm

    pipe = load_sd15_single_file(config, device="mlu:0")
    use_fp32_group_norm(pipe.unet)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
