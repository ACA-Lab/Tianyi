import torch

from tianyi.models.dpo_sd15_text2image_v1.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main("dpo_sd15_text2image_v1", load_pipeline)
