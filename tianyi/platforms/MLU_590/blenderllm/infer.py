"""Generate Blender scripts on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.blenderllm.infer import main

if __name__ == "__main__":
    if torch.backends.mlu.matmul.allow_tf32:
        raise RuntimeError("BlenderLLM requires MLU matmul TF32 disabled")
    main(device="mlu:0")
