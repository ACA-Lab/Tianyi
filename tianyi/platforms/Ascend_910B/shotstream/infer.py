"""Generate a single shot with ShotStream on Ascend 910B."""

import torch

from tianyi.models.shotstream.infer import generate, main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise
from tianyi.platforms.Ascend_910B.wan import write_video


def save_video(path, pixels, fps):
    write_video(path, pixels.to(torch.uint8), fps)


def generate_shot(pipeline, request, frames, fps):
    pipeline.draw_like = PhiloxNoise(request["seed"]).like
    generate(pipeline, request, frames, fps, writer=save_video)


if __name__ == "__main__":
    use_fp32()
    main(device=torch.device("npu:0"), generate_video=generate_shot)
