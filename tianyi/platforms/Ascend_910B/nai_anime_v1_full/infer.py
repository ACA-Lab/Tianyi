import torch

from tianyi.models.nai_anime import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main("nai_anime_v1_full", loader=load_pipeline)
