from tianyi.models.watercolor_style_xl.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("watercolor_style_xl", load_pipeline)
