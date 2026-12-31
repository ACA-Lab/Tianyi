"""Generate a Wan2.1 FusionX VACE video on Ascend 910B."""

from functools import partial

from tianyi.models.video_diffusion import read_requests
from tianyi.models.wan21_fusionx_vace_fp8.infer import encode_webp
from tianyi.platforms.Ascend_910B.comfy_wan import generate, rgb_image


def save_video(webp, target, fps):
    encode_webp([webp], target)


if __name__ == "__main__":
    generate(
        "wan21_fusionx_vace_fp8",
        read_requests(__doc__, image_conditioned=True),
        partial(rgb_image, node="6"),
        save_video,
        prompt="4",
        negative="5",
        shift="8",
        sampler="9",
        output="11",
        npu_solver=True,
    )
