"""Generate a Ref2Font V3 character atlas on MetaX C500."""

from peft.tuners.lora import model as lora_model

from tianyi.models.ref2font_v3.infer import main


def bitsandbytes_available():
    return False


if __name__ == "__main__":
    lora_model.is_bnb_available = bitsandbytes_available
    lora_model.is_bnb_4bit_available = bitsandbytes_available
    main()
