"""Generate video with Wan 1.3B Motion Helper on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.models.wan_13b_motion_helper import infer

if __name__ == "__main__":
    os.environ["VHS_FORCE_FFMPEG_PATH"] = "/usr/bin/ffmpeg"
    run_text_to_video(
        Path(infer.__file__).parent,
        "6",
        __doc__,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        output_key="gifs",
        output_prefix="wan-motion",
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "VideoHelperSuite",
            "metadata_alpha_lora",
        ),
    )
