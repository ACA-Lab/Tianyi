"""Run AnimateDiff SparseCtrl Scribble with MLU matmul TF32."""

import sys

import torch
import torch_mlu  # noqa: F401


def prepare_device():
    sys.modules["transformer_engine"] = None
    sys.modules["xformers"] = None
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return "mlu:0"


if __name__ == "__main__":
    device = prepare_device()
    from tianyi.models.animatediff_sparsectrl_scribble.infer import main

    main(device)
