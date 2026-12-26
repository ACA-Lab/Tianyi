from tianyi.models.unico_castagna_2.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("unico_castagna_2", load_pipeline)
