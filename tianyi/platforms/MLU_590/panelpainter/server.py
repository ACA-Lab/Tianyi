"""Use the recorded PyTorch attention path with contiguous Q and K on MLU590."""

import os
import runpy
import sys
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision


def main():
    root = Path(os.environ["TIANYI_COMFY_ROOT"])
    sys.path.insert(0, str(root))

    import comfy.options

    comfy.options.enable_args_parsing()

    import comfy.ldm.modules.attention as attention
    import comfy.ldm.qwen_image.model as qwen

    set_precision(convolution_tf32=False)
    attend = qwen.optimized_attention_masked
    if attend is not attention.attention_pytorch:
        raise RuntimeError("PanelPainter requires ComfyUI's PyTorch attention")

    def contiguous_qk(query, key, *args, **kwargs):
        return attend(query.contiguous(), key.contiguous(), *args, **kwargs)

    qwen.optimized_attention_masked = contiguous_qk
    runpy.run_path(str(root / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
