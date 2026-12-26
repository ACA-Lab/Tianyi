"""Sample Monetico image tokens with the PyTorch 2.6 CPU generator."""

from unittest.mock import patch

import torch
from tianyi_meissonic import scheduler

from tianyi.models.monetico.infer import load_pipeline
from tianyi.platforms.Ascend_910B.monetico.sampler import token_sampler
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    with (
        token_sampler() as sampler,
        patch.object(scheduler, "sampler", sampler, create=True),
    ):
        main("monetico", load_pipeline, native_cpu=True)
