"""Generate LTXV 0.9.7 Distilled Q4_K_M videos on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_097_distilled_q4_k_m import infer

if __name__ == "__main__":
    os.environ["PATH"] = "/opt/tianyi/ffmpeg44/bin:" + os.environ["PATH"]
    run_image_to_video(
        Path(infer.__file__).parent,
        __doc__,
        image_node="7",
        prompt_node="4",
        seed_nodes=("11",),
        save_node="13",
        copy_input=True,
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-triton-backend",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ),
        encode=infer.encode_frames,
    )
