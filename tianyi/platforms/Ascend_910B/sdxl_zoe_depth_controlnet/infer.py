import torch

from tianyi.models.sdxl_zoe_depth_controlnet.infer import generate, load_pipeline
from tianyi.platforms.Ascend_910B.sdxl_controlnet import main

if __name__ == "__main__":
    torch.set_num_threads(4)
    main("sdxl_zoe_depth_controlnet", load_pipeline, generate_image=generate)
