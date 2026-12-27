from tianyi.models.qai_sd15_cuda.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("qai_sd15_cuda", load_pipeline)
