"""Generate images with Frosting Lane FLUX on MetaX C500."""

import peft.tuners.lora.model as lora

from tianyi.models.frosting_lane_flux.infer import main

if __name__ == "__main__":
    # FLUX.1-dev uses dense BF16 projections on C500.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    main()
