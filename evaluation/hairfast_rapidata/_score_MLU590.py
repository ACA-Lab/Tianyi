"""Run the four-image ImgEdit judge with native MLU FlashAttention."""

import os
import sys
import warnings
from pathlib import Path

from evaluation.imgedit._judge import judge


def main():
    os.environ.pop("TORCH_ALLOW_TF32_CNMATMUL_OVERRIDE", None)
    for package in ("deepspeed", "transformer_engine"):
        sys.modules[package] = None
    warnings.filterwarnings(
        "error",
        message=r".*(?:not currently supported on the MLU backend|fallback to run on CPU|fall back to CPU).*",
    )
    import torch
    import torch_mlu  # noqa: F401

    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.cnnl.deterministic = False
    judge(Path("/outputs"), processor_options={"use_fast": False})


if __name__ == "__main__":
    main()
