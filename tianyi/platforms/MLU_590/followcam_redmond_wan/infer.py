"""Generate FollowCam Redmond videos on MLU590."""

import sys
from pathlib import Path

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers", "bitsandbytes"):
        sys.modules[backend] = None

    from tianyi.models.followcam_redmond_wan import infer

    set_precision()
    run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        offload_device="mlu:0",
    )
