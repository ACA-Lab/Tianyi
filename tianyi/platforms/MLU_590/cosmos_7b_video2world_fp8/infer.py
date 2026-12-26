"""Animate a reference image with Cosmos Video2World FP8 on MLU590."""

import os
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

if __name__ == "__main__":
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "0"
    os.environ["PYTHONPATH"] = "/opt/tianyi/comfy-ltx-video:" + os.environ["PYTHONPATH"]
    run_image_workflow(
        Path(__file__).resolve().parents[3] / "models/cosmos_7b_video2world_fp8",
        __doc__,
        image_node="84",
        prompt_node="42",
        seed_nodes=("3",),
        seed_field="seed",
        save_node="69",
        prepare_adapter=prepare_native_server,
        encode=partial(encode_webp, fps=24),
    )
