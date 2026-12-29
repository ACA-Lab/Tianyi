from tianyi.models.z_image_turbo_dejpeg.infer import load_pipeline
from tianyi.platforms.Ascend_910B.z_image import main

if __name__ == "__main__":
    main("z_image_turbo_dejpeg", load_pipeline)
