from tianyi.models.cool_japan_diffusion_2_1_0.infer import load
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("cool_japan_diffusion_2_1_0", load)
