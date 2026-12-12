"""Select the same SkyReels SDPA path as A100 in each video process."""

import os
import sys
from runpy import run_path

if __name__ == "__main__":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    sys.modules["flash_attn"] = None
    sys.modules["flash_attn_interface"] = None
    run_path("/opt/tianyi/skyreels/generate_video.py", run_name="__main__")
