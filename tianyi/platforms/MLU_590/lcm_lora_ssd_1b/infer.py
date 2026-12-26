"""Run SSD-1B LCM-LoRA image editing on MLU590."""

import torch

from tianyi.models.lcm_lora_ssd_1b.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.mlu.set_device(0)
    set_precision()
    main(device="mlu:0")
