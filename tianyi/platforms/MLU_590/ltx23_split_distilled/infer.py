"""Generate video and audio with LTX-2.3 Split Distilled on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_split_distilled"

if __name__ == "__main__":
    os.environ["TIANYI_MLU_LTX_CNNL_TF32"] = "1"
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="8",
        prompt_node="4",
        seed_nodes=("12",),
        save_node="21",
        copy_input=True,
        prepare_adapter=headless_server,
    )
