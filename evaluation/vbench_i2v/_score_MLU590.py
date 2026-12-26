"""Run the VBench I2V judges in the MLU590 image."""

import os
import sys
from pathlib import Path

import packaging
import packaging.version
import pkg_resources

from ._score import main


def use_mixed_clip():
    import clip
    from clip.model import convert_weights

    load = clip.load

    def load_mixed(name, *args, **kwargs):
        model, preprocess = load(name, *args, **kwargs)
        # CPU loading casts the whole model to FP32. Restore CLIP's own
        # FP16 layers while keeping normalization and position weights in FP32.
        if Path(name).name in {"ViT-B-32.pt", "ViT-L-14.pt"}:
            convert_weights(model)
        return model, preprocess

    clip.load = load_mixed


if __name__ == "__main__":
    pkg_resources.packaging = packaging
    sys.modules["transformer_engine"] = None
    legacy_resize = os.environ.get("TIANYI_VBENCH_LEGACY_RESIZE") == "1"
    if legacy_resize:
        from tianyi.platforms.MLU_590.torchvision_resize import use_archived_resize

        use_archived_resize()
    if os.environ.get("TIANYI_VBENCH_CPU") == "1":
        if os.environ.get("TIANYI_VBENCH_MIXED_CLIP") == "1":
            use_mixed_clip()
        main("cpu")
    else:
        import torch
        import torch_mlu  # noqa: F401

        torch.mlu.set_device(0)
        torch.set_float32_matmul_precision("highest")
        torch.backends.mlu.matmul.allow_tf32 = False
        torch.backends.cnnl.allow_tf32 = True
        if legacy_resize or os.environ.get("TIANYI_VBENCH_DISABLE_CUSTOM_TF32") == "1":
            torch.backends.mlu.custom.allow_tf32 = False
        if os.environ.get("TIANYI_VBENCH_I2V_CLIP") == "1":
            main("cpu", clip_device="mlu:0")
        else:
            main("mlu:0")
