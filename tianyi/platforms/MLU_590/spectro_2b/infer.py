"""Generate videos with Spectro-2B on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.png_video import encode_frames
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models" / "spectro_2b"


def prepare_server(work, config):
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    config["server_args"].extend(("--bf16-unet", "--bf16-vae", "--fp16-text-enc"))
    headless_server(work, config)


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("7",),
        save_node="9",
        encode=encode_frames,
    )
