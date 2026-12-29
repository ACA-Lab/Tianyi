from tianyi.models.seaart_furry_xl.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("seaart_furry_xl", load_pipeline, exact_geglu=False)
