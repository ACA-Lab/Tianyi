"""Run the SD 1.5 Miorine Rembran LoRA on MLU590."""

import sys
from functools import partial

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    sys.modules["bitsandbytes"] = None
    from tianyi.models.ikuseiso_miorine_lora.infer import CONFIG, load_pipeline

    run_cli(partial(load_pipeline, device="mlu:0"), CONFIG, __doc__)
