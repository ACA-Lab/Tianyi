"""Generate videos with Open-Sora-Plan v1.3 on Ascend 910B."""

import json

import torch
from diffusers.schedulers import scheduling_euler_ancestral_discrete as euler
from opensora.sample import pipeline_opensora
from opensora.utils.sample_utils import prepare_pipeline
from opensora.utils.utils import set_seed

from tianyi.models.open_sora_plan_v13.infer import CONFIG, generate_video, pipeline_args
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


def video_noise(seed):
    # The initial latent and the 30 ancestral steps share the same stream.
    draw = PhiloxNoise(seed)

    def randn(shape, *, generator, device, dtype):
        if (
            generator is not None
            or dtype != torch.float16
            or tuple(shape) != (1, 8, 9, 44, 80)
        ):
            raise ValueError("Expected the FP16 latent for a 33-frame 640 x 352 clip")
        return draw(shape, device=device, dtype=dtype)

    return randn


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    use_fp32()
    pipeline = prepare_pipeline(
        pipeline_args(config), torch.float16, torch.device("npu:0")
    )
    for row in requests:
        set_seed(row["seed"], rank=0, device_specific=True)
        pipeline_opensora.randn_tensor = euler.randn_tensor = video_noise(row["seed"])
        generate_video(pipeline, config, row)


if __name__ == "__main__":
    main()
