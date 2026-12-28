"""Run the native SANA-Video 2B sampler on Ascend 910B."""

import os
from pathlib import Path

from tianyi.models.sana_video_2b_480p_native import infer
from tianyi.models.sana_video_native import run_cli

if __name__ == "__main__":
    os.environ["DISABLE_XFORMERS"] = "1"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    run_cli(
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        source_dir=Path("/opt/tianyi/sana-video-native"),
    )
