"""Generate HunyuanVideo-tuxemons clips on MLU590."""

import sys
import warnings
from pathlib import Path

from tianyi.models.hunyuan_video import load_hunyuanvideo
from tianyi.models.video_diffusion import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/hunyuanvideo_tuxemons/config.json"
)


def main():
    # Keep Diffusers on the MLU PyTorch path before it probes optional backends.
    for package in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[package] = None
    warnings.filterwarnings(
        "error",
        message=r"The operator .* is not currently supported on the MLU backend.*",
    )

    from diffusers.utils import export_to_video

    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    run_cli(load_hunyuanvideo, CONFIG, export_to_video, offload_device="mlu:0")


if __name__ == "__main__":
    main()
