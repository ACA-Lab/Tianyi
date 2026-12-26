from functools import partial

from tianyi.models.controlnet_sd15_tile.infer import edit, load_pipeline
from tianyi.platforms.Ascend_910B.controlnet_edit import main

if __name__ == "__main__":
    main("controlnet_sd15_tile", partial(load_pipeline, device="npu:0"), edit)
