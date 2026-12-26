"""Edit images with the Klein Base 9B Enhanced Details LoRA on MLU590."""

import json
import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/klein_base_9b_enhanced_details_lora/config.json"
)


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    import peft.tuners.lora.model as lora

    from tianyi.models.flux2_klein.model import edit, load_pipeline
    from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions

    set_precision()
    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    use_cpu_positions()

    def load(config):
        base = json.loads(Path(__file__).with_name("config.json").read_text())["base"]
        return load_pipeline(
            config,
            cpu_threads=4,
            offload_device="mlu:0",
            model_dir=download_files(**base),
        )

    run_cli(
        load,
        partial(edit, image_list=False, generator_device="cpu"),
        CONFIG,
        __doc__,
    )


if __name__ == "__main__":
    main()
