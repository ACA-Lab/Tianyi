from tianyi.models.dreamshaper_xl_1_0.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("dreamshaper_xl_1_0", load_pipeline)
