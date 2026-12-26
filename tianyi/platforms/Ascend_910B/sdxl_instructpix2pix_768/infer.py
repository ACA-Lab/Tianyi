from tianyi.models.sdxl_instructpix2pix_768.infer import edit, load_pipeline
from tianyi.platforms.Ascend_910B.sdxl_edit import main

if __name__ == "__main__":
    main("sdxl_instructpix2pix_768", load_pipeline, edit, draws=1)
