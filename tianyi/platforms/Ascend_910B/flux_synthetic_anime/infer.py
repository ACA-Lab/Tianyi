from functools import partial

import torch

from tianyi.models.diffusion_lora import load_named_adapter
from tianyi.platforms.Ascend_910B.flux import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main("flux_synthetic_anime", partial(load_named_adapter, device="npu:0"))
