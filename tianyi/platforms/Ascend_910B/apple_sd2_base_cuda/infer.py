import torch

from tianyi.models.apple_sd2_base_cuda.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main("apple_sd2_base_cuda", load_pipeline)
