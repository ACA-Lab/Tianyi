"""Start the native ComfyUI Z-Image workflows on MLU590."""

import os
import runpy
import sys
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision


def force_full_load():
    import comfy.model_management as management

    original = management.load_models_gpu

    def load(
        models,
        memory_required=0,
        force_patch_weights=False,
        minimum_memory_required=None,
        force_full_load=False,
    ):
        return original(
            models,
            memory_required=memory_required,
            force_patch_weights=force_patch_weights,
            minimum_memory_required=minimum_memory_required,
            force_full_load=True,
        )

    management.load_models_gpu = load


def run(prepare=None, *, convolution_tf32=True):
    set_precision(convolution_tf32=convolution_tf32)
    # The optional CUDA Triton backend falls back to eager operators on MLU.
    sys.modules["triton"] = None
    full_load = os.environ.get("TIANYI_MLU_COMFY_FULL_LOAD") == "1"
    if full_load or prepare is not None:
        from comfy import options

        options.enable_args_parsing()
    if full_load:
        force_full_load()
    if prepare is not None:
        prepare()
    runpy.run_path(
        str(Path(os.environ["TIANYI_COMFY_ROOT"]) / "main.py"), run_name="__main__"
    )


if __name__ == "__main__":
    run()
