"""Predict LucidFusion coordinate maps on MLU590."""

import sys

import torch
import torch_mlu  # noqa: F401


def main():
    sys.modules.update(deepspeed=None, transformer_engine=None)
    from tianyi.models.lucidfusion.infer import main as predict

    torch.set_num_threads(4)
    torch.backends.mlu.matmul.allow_tf32 = False
    predict(device="mlu:0")


if __name__ == "__main__":
    main()
