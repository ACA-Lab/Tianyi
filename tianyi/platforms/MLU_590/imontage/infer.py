"""Generate images with iMontage on MLU590."""

import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def load_sampler(root, checkpoint):
    from tianyi.models.imontage.infer import load_sampler as load

    set_precision()
    return load(root, checkpoint, accelerator=torch.mlu, backend="cncl")


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.imontage.infer import main

    main(load_sampler)
