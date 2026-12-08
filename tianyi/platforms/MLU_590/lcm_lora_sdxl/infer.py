"""Run SDXL LCM-LoRA image editing on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.lcm_lora_sdxl.infer import main

if __name__ == "__main__":
    torch.mlu.set_device(0)
    main(device="mlu:0")
