"""Animate a reference image with Wan2.2 Attack Sprite on MetaX C500."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import run_image_workflow


def encode_frames(files, output):
    # Match the A100 x264 thread count even on hosts with more CPU cores.
    with TemporaryDirectory() as folder:
        frames = Path(folder)
        for i, source in enumerate(files):
            (frames / f"{i:04d}.png").symlink_to(source)
        subprocess.run(
            [
                "/opt/tianyi/ffmpeg42/bin/ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "16",
                "-i",
                frames / "%04d.png",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-threads",
                "20",
                output,
            ],
            check=True,
        )


if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parents[3] / "models/wan22_sprite_animation",
        __doc__,
        image_node="97",
        prompt_node="93",
        seed_nodes=("86",),
        seed_field="noise_seed",
        save_node="120",
        copy_input=True,
        encode=encode_frames,
        extra_server_args=(
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
            "--disable-dynamic-vram",
        ),
    )
