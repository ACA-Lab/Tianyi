from tianyi.models.evt_v3.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("evt_v3", load_pipeline)
