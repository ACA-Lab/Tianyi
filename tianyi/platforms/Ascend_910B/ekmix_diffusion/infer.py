from tianyi.models.ekmix_diffusion.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("ekmix_diffusion", load_pipeline)
