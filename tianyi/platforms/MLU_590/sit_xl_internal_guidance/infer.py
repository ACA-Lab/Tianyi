"""Run the SiT-XL/2 Internal Guidance sampler on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.sit_xl_internal_guidance.infer import main

if __name__ == "__main__":
    torch.backends.mlu.matmul.allow_tf32 = True
    main(device="mlu")
