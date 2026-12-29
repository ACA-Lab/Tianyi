from tianyi.models.z_image_turbo_technically_color.infer import load_pipeline
from tianyi.platforms.Ascend_910B.z_image import main

if __name__ == "__main__":
    main("z_image_turbo_technically_color", load_pipeline)
