"""Edit a single RGB image with the Klein relative-depth LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine"):
        sys.modules[backend] = None

    import peft.tuners.lora.model as lora

    from tianyi.models.flux2_klein.model import load_pipeline
    from tianyi.models.klein_schematic_depth import infer
    from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions

    set_precision()
    use_cpu_positions()
    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    load = partial(
        load_pipeline, cpu_threads=4, sequential=True, offload_device="mlu:0"
    )
    edit = torch.inference_mode()(infer.edit)
    run_cli(load, edit, Path(infer.__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
