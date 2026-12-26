"""Generate an image with CoMPaSS FLUX.1 on MetaX C500."""

import peft.tuners.lora.model as lora

from tianyi.models.compass_flux_1.infer import main

if __name__ == "__main__":
    # The BF16 transformer uses dense LoRA layers on MACA.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    main()
