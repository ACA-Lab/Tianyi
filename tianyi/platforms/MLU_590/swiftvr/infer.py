"""Restore video with the SwiftVR BF16 pipeline on MLU590."""

import sys

import torch
import torch_mlu  # noqa: F401

if __name__ == "__main__":
    # SwiftVR selects SDPA. Keep Diffusers from probing the CUDA xFormers backend.
    sys.modules["xformers"] = None
    from tianyi.models.swiftvr.infer import main

    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    main(device="mlu:0")
