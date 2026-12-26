"""Reconstruct a 3D mesh from one RGB image on MLU590."""

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def prepare_runtime():
    set_precision()
    torch.mlu.set_device(0)
    torch.set_num_threads(4)


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.wala_sv_1b.infer import main

    main()
