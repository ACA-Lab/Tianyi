"""Generate with FLUX Union Pro 2.0 FP8 on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.flux_controlnet import generate_with_condition
from tianyi.models.flux_union_pro_2_fp8 import infer
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        partial(infer.load_components, offload="model"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate_with_condition,
    )
