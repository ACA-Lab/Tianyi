import torch

from tianyi.models.sd_image_conditioned.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import initial_noise


def plms_noise(seed, height, width):
    return initial_noise(seed, height, width, dtype=torch.float32).to("npu:0")


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", noise=plms_noise)
