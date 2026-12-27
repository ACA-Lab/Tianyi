import torch

from tianyi.models.laikadream_v1.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block


def sample(seed):
    return torch.from_numpy(normal_block(seed, (1, 100, 1, 1), 0)).to("npu:0")


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", sample=sample)
