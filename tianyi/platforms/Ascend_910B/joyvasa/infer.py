"""Animate portraits with JoyVASA on Ascend 910B."""

import torch

from tianyi.models.joyvasa.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise


def prepare_motion(pipeline, mode, seed):
    wrapper = (
        pipeline.live_portrait_wrapper_animal
        if mode == "animal"
        else pipeline.live_portrait_wrapper
    )
    wrapper.motion_generator.philox = PhiloxNoise(seed)


if __name__ == "__main__":
    use_fp32()
    main(seed_device=torch.npu.manual_seed_all, prepare_motion=prepare_motion)
