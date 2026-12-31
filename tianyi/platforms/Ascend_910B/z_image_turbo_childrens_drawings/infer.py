from tianyi.models.pixel_art_z_image_turbo.infer import load_pipeline
from tianyi.platforms.Ascend_910B.z_image import main

if __name__ == "__main__":
    main("z_image_turbo_childrens_drawings", load_pipeline)
