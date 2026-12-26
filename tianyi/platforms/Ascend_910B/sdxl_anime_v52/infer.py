from tianyi.models.sdxl_anime_v52.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("sdxl_anime_v52", load_pipeline)
