"""Run UniPic-2 image editing on MLU590."""

import sys

import torch
import torch_mlu  # noqa: F401


def main():
    sys.modules.update(deepspeed=None, transformer_engine=None, xformers=None)
    from tianyi.models.unipic2_kontext.infer import main as run

    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    run("mlu:0")


if __name__ == "__main__":
    main()
