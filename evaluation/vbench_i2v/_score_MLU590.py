"""Run the VBench I2V judges in the MLU590 image."""

import os
import sys

import packaging
import packaging.version
import pkg_resources

from ._score import main

if __name__ == "__main__":
    pkg_resources.packaging = packaging
    sys.modules["transformer_engine"] = None
    if os.environ.get("TIANYI_VBENCH_CPU") == "1":
        main("cpu")
    else:
        import torch
        import torch_mlu  # noqa: F401

        torch.mlu.set_device(0)
        torch.set_float32_matmul_precision("highest")
        torch.backends.mlu.matmul.allow_tf32 = False
        torch.backends.cnnl.allow_tf32 = True
        legacy_resize = os.environ.get("TIANYI_VBENCH_LEGACY_RESIZE") == "1"
        if legacy_resize or os.environ.get("TIANYI_VBENCH_DISABLE_CUSTOM_TF32") == "1":
            torch.backends.mlu.custom.allow_tf32 = False
        if legacy_resize:
            from tianyi.platforms.MLU_590.torchvision_resize import use_archived_resize

            use_archived_resize()
        if os.environ.get("TIANYI_VBENCH_I2V_CLIP") == "1":
            main("cpu", clip_device="mlu:0")
        else:
            main("mlu:0")
