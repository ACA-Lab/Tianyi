"""Generate images with the M3LT SDXL LoRA on MetaX C500."""

from functools import partial
from pathlib import Path

from tianyi.models.sdxl_m3lt import infer
from tianyi.platforms.MUXI_C500._sdxl_projections import load_lora_pipeline

if __name__ == "__main__":
    load_pipeline = partial(load_lora_pipeline, loader=infer.load_pipeline)
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
