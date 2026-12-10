"""Generate Wan2.1 LongCat step 1000 video on MLU590."""

import sys
import warnings
from pathlib import Path


def main():
    for optional in ("deepspeed", "flash_attn", "transformer_engine", "xformers"):
        sys.modules[optional] = None
    warnings.filterwarnings(
        "error",
        message=r"The operator .* is not currently supported on the MLU backend.*",
    )

    from tianyi.models.video_diffusion import run_cli, write_rounded_video
    from tianyi.models.wan_longcat import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/wan21_longcat_step1000/config.json"
    )
    run_cli(
        load_pipeline,
        config,
        save_video=write_rounded_video,
        placement_override="resident",
        resident_device="mlu:0",
    )


if __name__ == "__main__":
    main()
