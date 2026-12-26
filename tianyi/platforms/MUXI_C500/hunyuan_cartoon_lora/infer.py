"""Generate clips with HunyuanVideo Cartoon LoRA on MetaX C500."""

import os
from runpy import run_module

if __name__ == "__main__":
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    run_module("tianyi.models.hunyuan_cartoon_lora.infer", run_name="__main__")
