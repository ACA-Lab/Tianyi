from tianyi.models.basil_mix.infer import load_model
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("basil_mix", load_model)
