from tianyi.models.apple_sdxl_base_cuda.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("apple_sdxl_base_cuda", load_pipeline)
