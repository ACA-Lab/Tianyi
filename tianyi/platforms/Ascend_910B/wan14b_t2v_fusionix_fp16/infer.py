"""Generate a video with Wan14B T2V FusioniX FP16."""

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_wan import generate, save_video

if __name__ == "__main__":
    generate(
        "wan14b_t2v_fusionix_fp16",
        read_requests(__doc__),
        save=save_video,
        prompt="5",
        negative="6",
        shift="8",
        sampler="9",
        output="11",
    )
