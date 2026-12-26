"""Generate images with Illustrij v17 on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models" / "illustrij_v17"


def prepare_server(work, config):
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    config["server_args"].extend(("--fp16-unet", "--fp16-text-enc", "--bf16-vae"))
    headless_server(work, config)


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "2",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("5",),
        seed_field="seed",
        save_node="7",
        output_prefix="image",
    )
