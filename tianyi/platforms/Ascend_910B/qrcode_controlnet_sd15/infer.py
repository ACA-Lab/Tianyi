from functools import partial

from tianyi.models.qrcode_controlnet_sd15.infer import generate, load_pipeline
from tianyi.platforms.Ascend_910B.controlnet_edit import main, move_to_npu

if __name__ == "__main__":
    loader = partial(load_pipeline, configure_offload=move_to_npu)
    main("qrcode_controlnet_sd15", loader, generate)
