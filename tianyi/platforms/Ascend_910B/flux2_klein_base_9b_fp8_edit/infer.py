from tianyi.models.flux2_klein_4b_fp8_edit.model import load_pipeline
from tianyi.platforms.Ascend_910B.klein import main

if __name__ == "__main__":
    main("flux2_klein_base_9b_fp8_edit", load_pipeline, image_list=False)
