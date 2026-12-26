from functools import partial

import torch

from tianyi.models.docugan.infer import main
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_noise, start_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def run(entry):
    use_fp32()
    torch.set_num_threads(4)
    with start_generator() as worker:
        entry(device="npu:0", draw=partial(cpu_noise, worker))


if __name__ == "__main__":
    run(main)
