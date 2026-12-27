from tianyi.models.juggernaut_xi_v11.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("juggernaut_xi_v11", load_pipeline)
