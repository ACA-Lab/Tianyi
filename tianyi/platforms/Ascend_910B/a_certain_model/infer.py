from tianyi.models.a_certain_model.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("a_certain_model", load_pipeline)
