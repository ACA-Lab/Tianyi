from tianyi.models.sd21_textual_inversion import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("knollingcase_sd2_embedding", load_pipeline)
