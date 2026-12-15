"""Generate an image with FLUX Synthetic Anime on MetaX C500."""

import peft.tuners.lora.model as lora

from tianyi.models.flux_synthetic_anime.infer import main

if __name__ == "__main__":
    # The BF16 transformer uses dense LoRA layers on MACA.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    main()
