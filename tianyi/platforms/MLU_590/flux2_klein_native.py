"""Run the stock BF16 Klein pipeline with its weights on MLU590."""

import sys
from functools import partial


def run_native_edit(config, description):
    for module in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[module] = None

    import peft.tuners.lora.model as lora

    from tianyi.models.flux2_klein.model import edit, load_pipeline
    from tianyi.models.image_to_image import run_cli
    from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions
    from tianyi.platforms.MLU_590.precision import set_precision

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    use_cpu_positions()
    run_cli(
        partial(load_pipeline, device="mlu:0", cpu_threads=4),
        partial(edit, image_list=False, generator_device="mlu:0"),
        config,
        description,
    )
