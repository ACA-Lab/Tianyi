"""Sample Monetico image tokens with the PyTorch 2.6 CPU generator."""

import torch
from tianyi_meissonic import scheduler

from tianyi.models.monetico.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main
from tianyi.platforms.Ascend_910B.token_sampler import token_sampler

if __name__ == "__main__":
    torch.set_num_threads(4)
    with token_sampler(scheduler):
        main("monetico", load_pipeline, native_cpu=True)
