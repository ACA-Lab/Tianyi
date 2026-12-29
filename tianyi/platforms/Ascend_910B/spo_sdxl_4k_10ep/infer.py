from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("spo_sdxl_4k_10ep", load_pipeline, exact_geglu=False)
