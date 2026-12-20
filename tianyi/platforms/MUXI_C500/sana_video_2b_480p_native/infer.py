"""Generate 480p clips with the native SANA-Video 2B checkpoint on MetaX C500."""

import os
from pathlib import Path

from tianyi.models import sana_video_native
from tianyi.models.sana_video_2b_480p_native import infer

if __name__ == "__main__":
    os.environ["DISABLE_XFORMERS"] = "1"
    os.environ["GDN_DISABLE_COMPILE"] = "1"
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/usr/bin/ffmpeg"
    sana_video_native.SOURCE = Path("/opt/tianyi/sana-wm")
    sana_video_native.run_cli(Path(infer.__file__).with_name("config.json"), __doc__)
