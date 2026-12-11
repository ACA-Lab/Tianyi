"""Generate a scene from a subject reference with OminiControl on MetaX C500."""

import peft.tuners.lora.model as lora

from tianyi.models.ominicontrol_subject.infer import main

if __name__ == "__main__":
    # The subject adapter uses dense BF16 weights.
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    main()
