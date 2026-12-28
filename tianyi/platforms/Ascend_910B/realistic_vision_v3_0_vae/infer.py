from tianyi.models.realistic_vision import load_pipeline
from tianyi.platforms.Ascend_910B.sd_euler_ancestral import main

if __name__ == "__main__":
    main("realistic_vision_v3_0_vae", load_pipeline)
