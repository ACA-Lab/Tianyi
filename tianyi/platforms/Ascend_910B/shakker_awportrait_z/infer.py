from tianyi.models.shakker_awportrait_z.infer import load_pipeline
from tianyi.platforms.Ascend_910B.z_image import main

if __name__ == "__main__":
    main("shakker_awportrait_z", load_pipeline)
