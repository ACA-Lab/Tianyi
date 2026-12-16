"""Generate panoramas with Qwen 360 Diffusion on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/qwen_360_diffusion/config.json"


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.qwen_360_diffusion.infer import load_pipeline as load_qwen

    return load_qwen(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
