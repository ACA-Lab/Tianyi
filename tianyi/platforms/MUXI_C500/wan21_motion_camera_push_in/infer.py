"""Animate a camera push-in with Wan2.1 on MetaX C500."""

import os
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.wan21_motion_camera_push_in import infer as reference

if __name__ == "__main__":
    os.environ["VHS_FORCE_FFMPEG_PATH"] = get_ffmpeg_exe()
    run_image_workflow(
        Path(reference.__file__).parent,
        __doc__,
        image_node="52",
        prompt_node="6",
        seed_nodes=("3",),
        seed_field="seed",
        save_node="30",
        output_key="gifs",
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--reserve-vram",
            "6",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "VideoHelperSuite",
        ),
    )
