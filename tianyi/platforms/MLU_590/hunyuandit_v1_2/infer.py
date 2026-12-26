"""Generate images with HunyuanDiT v1.2 on MLU590."""

import sys
from functools import partial

from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import run

if __name__ == "__main__":
    # Keep the T5LayerNorm from Transformers so the attention inputs stay in FP16.
    sys.modules["apex.normalization"] = None
    prepare_runtime()
    from tianyi.models.hunyuandit_v1_2.infer import load_pipeline

    run("hunyuandit_v1_2", __doc__, loader=partial(load_pipeline, device="mlu:0"))
