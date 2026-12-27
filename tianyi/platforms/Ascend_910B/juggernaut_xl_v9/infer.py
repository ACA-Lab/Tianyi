from tianyi.models.juggernaut_xl_v9.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("juggernaut_xl_v9", load_pipeline)
