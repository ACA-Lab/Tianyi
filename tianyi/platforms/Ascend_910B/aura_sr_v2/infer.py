import torch

from tianyi.models.aura_sr_v2 import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

upscale = infer.upscale


def load_model():
    use_fp32()
    torch.set_num_threads(4)
    return infer.load_model(device="npu:0")


if __name__ == "__main__":
    infer.main(load_model)
