from tianyi.models.lykon_anylora.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("lykon_anylora", load_pipeline)
