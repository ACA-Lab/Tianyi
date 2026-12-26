"""Animate a reference image with RuneXX LTX-2.3 on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_runexx_workflows"

if __name__ == "__main__":
    os.environ["VHS_FORCE_FFMPEG_PATH"] = (
        "/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    )
    run_image_to_video(
        MODEL,
        __doc__,
        image_node="167",
        prompt_node="352",
        prompt_key="value",
        seed_nodes=("114", "115"),
        save_node="140",
        output_key="gifs",
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "KJControl",
            "VideoHelperSuite",
        ),
    )
