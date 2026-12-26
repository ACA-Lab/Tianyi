"""Generate video with CogVideoX-Fun V1.1 reward LoRAs on MetaX C500."""

import os
from runpy import run_module

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    run_module(
        "tianyi.models.cogvideox_fun_v11_reward_loras.infer", run_name="__main__"
    )
