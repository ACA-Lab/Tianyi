"""Run LTX-2.3 Distilled image-to-video on MLU590."""

import sys
from functools import partial
from pathlib import Path


def main():
    # Sequential offload only uses the native Torch and Accelerate hooks.
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.ltx23_distilled_diffusers_i2v.infer import (
        first_frame,
        load_pipeline,
    )
    from tianyi.models.video_diffusion import run_cli, write_rounded_video
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline,
        models / "ltx23_distilled_diffusers_i2v" / "config.json",
        image_conditioned=True,
        prepare_condition=first_frame,
        save_video=partial(write_rounded_video, format="FFMPEG"),
        offload_device="mlu:0",
    )


if __name__ == "__main__":
    main()
