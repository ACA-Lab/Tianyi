from tianyi.models.sam_segmentation_controlnet.infer import generate, load_pipeline
from tianyi.platforms.Ascend_910B.sd15_edit import main

if __name__ == "__main__":
    main("sam_segmentation_controlnet", load_pipeline, generate)
