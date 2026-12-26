"""Generate depth-conditioned clips with LTX-Video 0.9.7 on MetaX C500."""

import os
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.ltx097_depth_control import infer

if __name__ == "__main__":
    os.environ["VHS_FORCE_FFMPEG_PATH"] = get_ffmpeg_exe()
    model_dir = Path(infer.__file__).resolve().parent
    infer.run_control_workflow(
        model_dir,
        __doc__,
        infer.prepare_depth_clips,
        custom_nodes="/opt/tianyi/ltx097-depth-nodes",
        server_args=["--lowvram", "--reserve-vram", "6", "--cpu-vae"],
    )
