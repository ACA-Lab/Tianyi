from tianyi.models.dreamshaper_xl_lightning.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("dreamshaper_xl_lightning", load_pipeline)
