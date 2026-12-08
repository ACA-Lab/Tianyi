"""Run LightningDiT XL/1 with VA-VAE on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.lightningdit_xl_64ep.infer import main

if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    main(device="mlu")
