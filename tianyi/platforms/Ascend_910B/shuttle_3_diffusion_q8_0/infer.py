from tianyi.models.shuttle_3_diffusion_q8_0.infer import load_pipeline
from tianyi.platforms.Ascend_910B.flux import main

if __name__ == "__main__":
    main("shuttle_3_diffusion_q8_0", load_pipeline)
