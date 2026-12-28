import torch

from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("realvis_xl_v3_0_turbo", load_pipeline, latent_dtype=torch.float32)
