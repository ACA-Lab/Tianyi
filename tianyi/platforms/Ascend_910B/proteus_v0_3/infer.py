from tianyi.models.proteus_v0_2.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("proteus_v0_3", load_pipeline)
