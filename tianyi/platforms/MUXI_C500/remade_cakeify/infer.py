"""Animate an image with Remade Cakeify on MetaX C500."""

import os
from pathlib import Path

import imageio_ffmpeg

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    os.environ["VHS_FORCE_FFMPEG_PATH"] = imageio_ffmpeg.get_ffmpeg_exe()
    run_image_workflow(
        Path(__file__).resolve().parents[3] / "models/remade_cakeify",
        __doc__,
        image_node="18",
        prompt_node="16",
        prompt_key="positive_prompt",
        seed_nodes=("27",),
        seed_field="seed",
        save_node="48",
        output_key="gifs",
        copy_input=True,
        server_args=("--disable-cuda-malloc",),
    )
