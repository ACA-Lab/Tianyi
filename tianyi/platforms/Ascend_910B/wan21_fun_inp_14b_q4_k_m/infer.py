"""Animate a reference image with Wan2.1 Fun InP Q4_K_M."""

from pathlib import Path

import imageio_ffmpeg

from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_wan import generate


def start_image(row, graph, models):
    import folder_paths

    image = Path(row["image"]).resolve()
    folder_paths.set_input_directory(str(image.parent))
    graph["11"]["inputs"]["image"] = image.name


def save_video(webp, target, fps):
    encode_webp_h264(
        [webp],
        target,
        fps=fps,
        preset="fast",
        faststart=True,
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe(),
    )


if __name__ == "__main__":
    generate(
        "wan21_fun_inp_14b_q4_k_m",
        read_requests(__doc__, image_conditioned=True),
        start_image,
        save_video,
        prompt="4",
        negative="5",
        shift="7",
        sampler="8",
        output="10",
    )
