"""Generate a video with the Wallace and Gromit LTXV LoRA on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltxv_wallace_gromit"


def prepare(work, config):
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    config["server_args"].extend(
        ("--bf16-unet", "--async-offload", "2", "--use-pytorch-cross-attention")
    )
    headless_server(work, config)


if __name__ == "__main__":
    run_text_workflow(MODEL, "4", __doc__, prepare_adapter=prepare, seed_nodes=("9",))
