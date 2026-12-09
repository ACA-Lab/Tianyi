"""Set the archived FP8 inference policy on the shared ComfyUI server."""

import runpy
import sys
from functools import partial

import torch

from tianyi.models.comfy_video import COMFY
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_sdpa import query_chunked_sdpa


def main():
    main_path = COMFY / "main.py"
    sys.argv[0] = str(main_path)
    sys.path.insert(0, str(COMFY))
    set_precision()

    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.ops
    import comfy.sd

    original = comfy.sd.load_clip

    def load_clip(
        ckpt_paths,
        embedding_directory=None,
        clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
        model_options=None,
        disable_dynamic=False,
    ):
        model_options = {
            **(model_options or {}),
            "load_device": torch.device("mlu:0"),
            "offload_device": torch.device("cpu"),
            "initial_device": torch.device("cpu"),
        }
        return original(
            ckpt_paths,
            embedding_directory,
            clip_type,
            model_options=model_options,
            disable_dynamic=disable_dynamic,
        )

    comfy.sd.load_clip = load_clip
    comfy.ops.scaled_dot_product_attention = partial(
        query_chunked_sdpa,
        attention=comfy.ops.scaled_dot_product_attention,
        score_multiplier=1,
    )
    runpy.run_path(str(main_path), run_name="__main__")


if __name__ == "__main__":
    main()
