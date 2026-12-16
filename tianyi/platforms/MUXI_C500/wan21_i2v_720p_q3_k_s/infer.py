"""Animate one image with Wan2.1 I2V 720p Q3_K_S on MetaX C500."""

import os
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp
from tianyi.models.wan21_i2v_720p_q3_k_s import infer as reference

if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/opt/tianyi/ffmpeg44/bin/ffmpeg"
    run_image_to_video(
        Path(reference.__file__).parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=partial(encode_webp, fps=16),
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
    )
