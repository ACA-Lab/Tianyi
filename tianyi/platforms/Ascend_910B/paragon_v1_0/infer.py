from tianyi.models.paragon_v1_0.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sd_euler_ancestral import main

if __name__ == "__main__":
    main("paragon_v1_0", load_pipeline)
