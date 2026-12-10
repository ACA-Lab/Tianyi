"""Animate a reference image with LTXV 0.9 Q4_K_M on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server


def prepare_server(work, config):
    os.environ["TORCH_ALLOW_TF32_CNNL_OVERRIDE"] = "0"
    os.environ["TIANYI_MLU_LTX_LEGACY_VAE"] = "1"
    config["server_args"].extend(("--disable-dynamic-vram", "--highvram"))
    prepare_gguf_server(work, config)


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_workflow(
        models / "ltxv_09_q4_k_m",
        __doc__,
        image_node="78",
        prompt_node="6",
        seed_nodes=("72",),
        save_node="41",
        prepare_adapter=prepare_server,
        encode=encode_webp,
        server_module="tianyi.platforms.MLU_590.ltxv_09_q4_k_m.server",
    )
