"""Generate a 1990s-style animated clip with LTX-2.3 on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_90s_animation"


def prepare_server(work, config):
    headless_server(work, config)
    config["server_args"].extend(
        ("--async-offload", "2", "--bf16-unet", "--disable-cuda-malloc")
    )


if __name__ == "__main__":
    os.environ.update(
        OMP_NUM_THREADS="8",
        TOKENIZERS_PARALLELISM="false",
        TORCH_MLU_IMPLICIT_DOUBLE_TO_FLOAT="0",
    )
    run_text_workflow(MODEL, "5", __doc__, prepare_adapter=prepare_server)
