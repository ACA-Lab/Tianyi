"""Run the native Netflix VOID pass-1 pipeline on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.void_video_edit.infer import main

if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = False
    main()
