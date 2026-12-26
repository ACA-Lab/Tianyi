"""Generate depth-conditioned SDXL images with ControlNet Union on MLU590."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from tianyi.models.image_to_image import read_requests
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/controlnet_union_promax/config.json"
)


def configure_precision():
    for backend in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[backend] = None
    set_precision(convolution_tf32=False)
    torch.backends.cnnl.deterministic = True
    torch.backends.mlu.allow_fp16_bf16_reduction_math_sdp(False)


def main():
    configure_precision()
    from tianyi.models.controlnet_union_promax.infer import generate, load_pipeline

    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    seed = requests[0]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)
    torch.set_num_threads(4)
    generate(load_pipeline(config, device="mlu"), requests, config)


if __name__ == "__main__":
    main()
