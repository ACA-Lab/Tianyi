"""Generate Arcane-style LTXV clips on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltxv_arcane_style"


def prepare_server(work, config):
    os.environ["TORCH_ALLOW_TF32_CNNL_OVERRIDE"] = "0"
    args = config["server_args"]
    args.remove("--cpu-vae")
    args.extend(
        (
            "--disable-dynamic-vram",
            "--bf16-unet",
            "--fp32-vae",
            "--use-pytorch-cross-attention",
        )
    )
    headless_server(work, config)


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("9",),
        server_module="tianyi.platforms.MLU_590.ltxv_arcane_style.server",
    )
