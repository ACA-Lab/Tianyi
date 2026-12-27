import torch

from tianyi.models.facegen_v1.infer import main
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32


def generate(model, seed):
    noise = Philox(seed, 1).draw((1, 128, 1, 1), device="cpu", dtype=torch.float32)
    return model(noise.to("npu:0")).cpu()


if __name__ == "__main__":
    use_fp32()
    main(device="npu:0", sample=generate)
