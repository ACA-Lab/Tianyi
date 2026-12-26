"""Edit a pair of synthetic portraits with FLUX.2 Klein 9B on MetaX C500."""

from runpy import run_module

import peft.tuners.lora.model as lora

if __name__ == "__main__":
    # Load the BF16 adapter without probing CUDA bitsandbytes kernels.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_module("tianyi.models.klein_9b_synvis_face_swap.infer", run_name="__main__")
