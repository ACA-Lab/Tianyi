"""Generate from a control image with InstantX Qwen-Image ControlNet Union."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.instantx_qwen_controlnet_union import infer
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).parents[3]
    / "models"
    / "instantx_qwen_controlnet_union"
    / "config.json"
)


def load_pipeline(config):
    set_precision()
    return infer.load_pipeline(config, device="mlu")


if __name__ == "__main__":
    run_cli(load_pipeline, infer.generate, CONFIG, __doc__)
