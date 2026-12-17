"""Generate 16-frame OpenVid STDiT clips on one MLU590."""

import sys

import torch
import torch_mlu  # noqa: F401


def prepare_runtime():
    sys.modules["transformer_engine"] = None
    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.openvid_stdit.infer import main

    main(device="mlu:0")
