import torch

from tianyi.models.el_zipang.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main("el_zipang", load_pipeline)
