from tianyi.models.color_canny_controlnet.infer import generate
from tianyi.platforms.Ascend_910B.controlnet import main

if __name__ == "__main__":
    main("color_canny_controlnet", generate)
