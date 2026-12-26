import torch

from tianyi.models.eimis_semi_realistic.infer import main
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    with cpu_generator():
        main(device="npu:0")
