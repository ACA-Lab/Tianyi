"""Generate a video with BindWeave and Qwen2.5-VL on one MLU590."""

import torch

from tianyi.models.bindweave.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import headless_server
from tianyi.platforms.MLU_590.precision import set_precision


def prepare_server(work, config):
    torch.mlu.empty_cache()
    config["server_args"] = [
        "--reserve-vram",
        "4",
        "--disable-cuda-malloc",
        "--disable-smart-memory",
        "--disable-all-custom-nodes",
        "--whitelist-custom-nodes",
        "ComfyUI-WanVideoWrapper",
        "load_qwen_feature.py",
    ]
    headless_server(work, config)


if __name__ == "__main__":
    set_precision(convolution_tf32=False)
    main(device="mlu:0", prepare_server=prepare_server)
