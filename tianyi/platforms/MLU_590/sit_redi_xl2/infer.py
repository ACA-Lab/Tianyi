"""Run the SiT-ReDi XL/2 ImageNet sampler on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.sit_redi_xl2.infer import main

if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    main(device="mlu")
