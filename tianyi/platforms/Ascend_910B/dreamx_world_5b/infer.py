import torch

from tianyi.models.dreamx_world_5b.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise

if __name__ == "__main__":
    use_fp32()
    with torch.inference_mode():
        main(device="npu:0", noise_factory=lambda seed: PhiloxNoise(seed).like)
