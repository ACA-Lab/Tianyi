"""Animate a reference image with StableAnimator on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download

from tianyi.models.stable_animator.infer import main

if __name__ == "__main__":
    torch.mlu.set_device(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    snapshot_download(
        "leonelhs/facexlib",
        revision="d3ad6bbf8333a8f4286c9cdd71b12dc7cd66fd8a",
        allow_patterns=[
            "detection_Resnet50_Final.pth",
            "parsing_bisenet.pth",
            "parsing_parsenet.pth",
        ],
        local_dir=Path(torch.hub.get_dir()) / "checkpoints",
    )
    with torch.inference_mode():
        main(device="mlu:0")
