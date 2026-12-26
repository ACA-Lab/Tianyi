"""Run one Qiqi stage in a fresh process with Cambricon's CUDA compatibility layer."""

import runpy
import sys
from pathlib import Path


def main():
    for package in ("bitsandbytes", "flash_attn", "xformers", "deepspeed"):
        sys.modules[package] = None

    import torch.cuda.comm  # noqa: F401
    from torch_mlu.utils import gpu_migration  # noqa: F401

    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    sys.argv.pop(0)
    if Path(sys.argv[0]).name == "inference_Decoder.py":
        from tianyi.platforms.MLU_590.animegamer.decoder import prepare_convolutions

        prepare_convolutions()

    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
