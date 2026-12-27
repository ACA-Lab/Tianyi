from tianyi.models.sdxl_dexined_controlnet.infer import load_controlnet
from tianyi.platforms.Ascend_910B.sdxl_controlnet import main

if __name__ == "__main__":
    main("sdxl_dexined_controlnet", load_controlnet)
