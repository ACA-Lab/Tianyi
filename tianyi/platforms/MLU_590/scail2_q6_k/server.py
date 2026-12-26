"""Enable the SAM 3.1 mask resize and SCAIL-2 native attention on MLU590."""

import runpy
import sys

import torch
import torch_mlu  # noqa: F401

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.scail2_q6_k.mask_resize import TrackerFunctional
from tianyi.platforms.MLU_590.scail_attention import (
    install_attention,
    load_eager_kitchen,
)


def admits(q, k, v, options):
    return (
        options.get("attn_mask") is None
        and options.get("scale") is None
        and not options.get("enable_gqa", False)
        and all(
            tensor.shape == (1, 40, 21952, 128)
            and tensor.dtype == torch.float16
            and tensor.device == q.device
            and tensor.layout == torch.strided
            for tensor in (q, k, v)
        )
        and v.stride(-1) == 1
    )


def main():
    main_path = COMFY / "main.py"
    sys.argv[0] = str(main_path)
    sys.path.insert(0, str(COMFY))
    load_eager_kitchen()

    import comfy.options

    comfy.options.enable_args_parsing()
    from comfy.ldm.sam3 import tracker
    from comfy.ldm.wan.model import SCAIL2WanModel

    tracker.F = TrackerFunctional()
    install_attention(SCAIL2WanModel, admits)
    runpy.run_path(str(main_path), run_name="__main__")


if __name__ == "__main__":
    main()
