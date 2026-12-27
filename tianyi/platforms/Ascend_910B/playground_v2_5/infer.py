from tianyi.models.stable_diffusion_xl import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    # EDM DPM-Solver++ only draws noise for the initial latent.
    main("playground_v2_5", load_pipeline, draws_per_step=0)
