"""Animate a reference image with Phantom Wan 14B FusionX."""

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_wan import generate, start_image

if __name__ == "__main__":
    generate(
        "phantom_wan14b_fusionx_q6_k",
        read_requests(__doc__, image_conditioned=True),
        start_image,
        prompt="5",
        negative="6",
        shift="8",
        sampler="9",
        output="18",
        npu_solver=True,
        quantized=True,
    )
