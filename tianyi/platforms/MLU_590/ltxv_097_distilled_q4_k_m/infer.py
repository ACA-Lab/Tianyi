"""Animate a reference with LTXV 0.9.7 Distilled Q4_K_M on MLU590."""

import os
from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_097_distilled_q4_k_m.infer import encode_frames
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    config["server_args"].extend(("--base-directory", "/opt/tianyi/ltx-gguf"))
    headless_server(work, config)
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_workflow(
        models / "ltxv_097_distilled_q4_k_m",
        __doc__,
        image_node="7",
        prompt_node="4",
        seed_nodes=("11",),
        save_node="13",
        copy_input=True,
        prepare_adapter=prepare_server,
        encode=partial(encode_frames, ffmpeg="/opt/tianyi/ffmpeg44/bin/ffmpeg"),
    )
