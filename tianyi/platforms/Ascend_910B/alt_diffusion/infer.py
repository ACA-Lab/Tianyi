from tianyi.models.alt_diffusion_pipeline import load_pipeline
from tianyi.platforms.Ascend_910B.alt import main

if __name__ == "__main__":
    main("alt_diffusion", load_pipeline)
