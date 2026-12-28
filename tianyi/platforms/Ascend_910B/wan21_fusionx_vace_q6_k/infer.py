"""Animate a reference image with Wan2.1 FusionX VACE Q6_K."""

import imageio_ffmpeg

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan21_fusionx_vace_q6_k.infer import encode_frames
from tianyi.platforms.Ascend_910B.comfy_wan import generate, start_image


def save_video(webp, target, fps):
    encode_frames([webp], target, ffmpeg=imageio_ffmpeg.get_ffmpeg_exe())


if __name__ == "__main__":
    generate(
        "wan21_fusionx_vace_q6_k",
        read_requests(__doc__, image_conditioned=True),
        start_image,
        save_video,
        prompt="5",
        negative="6",
        shift="8",
        sampler="9",
        output="12",
        npu_solver=True,
    )
