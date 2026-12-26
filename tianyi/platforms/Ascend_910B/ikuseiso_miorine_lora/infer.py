import torch

from tianyi.models.ikuseiso_miorine_lora.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main("ikuseiso_miorine_lora", load_pipeline)
