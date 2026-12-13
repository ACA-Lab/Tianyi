"""Run the shared Pixal3D pipeline with the MLU sparse operators."""

import torch
import torch_mlu  # noqa: F401

from .sparse import install_flex_gemm


def configure():
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    install_flex_gemm()


if __name__ == "__main__":
    from tianyi.models.pixal3d.infer import main

    configure()
    main()
