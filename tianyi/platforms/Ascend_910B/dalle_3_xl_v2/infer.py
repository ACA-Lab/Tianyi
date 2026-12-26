from tianyi.models.dalle_3_xl_v2.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("dalle_3_xl_v2", load_pipeline)
