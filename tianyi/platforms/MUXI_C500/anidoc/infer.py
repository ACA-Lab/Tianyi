"""Run AniDoc with the shared checkpoint loader and C500 tracking kernels."""

import os

from tianyi.models.anidoc import infer
from tianyi.platforms.MUXI_C500.anidoc.precision import convolution_layout

if __name__ == "__main__":
    os.environ["TIANYI_ANIDOC_SOURCE"] = "/opt/tianyi/anidoc"
    with convolution_layout():
        infer.main()
