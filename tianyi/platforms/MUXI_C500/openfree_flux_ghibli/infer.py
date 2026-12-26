"""Generate images with the OpenFree FLUX Ghibli LoRA on MetaX C500."""

from pathlib import Path

import peft.tuners.lora.model as lora

from tianyi.models.openfree_flux_ghibli import infer
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    # Keep PEFT on dense BF16 layers without loading the CUDA bitsandbytes extension.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_cli(infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
