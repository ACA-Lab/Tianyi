"""Edit a scene with the FlyMyAI InScene LoRA on MetaX C500."""

import peft.tuners.lora.model as lora

from tianyi.platforms.MUXI_C500.qwen_edit import run

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run("qwen_edit_inscene_2509", __doc__)
