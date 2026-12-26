"""Generate a video with the LTX-2 Fluid Burst LoRA on MLU590."""

import os
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltx19_t2v import load_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx2_fluid_burst"

if __name__ == "__main__":
    os.environ.update(
        OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8"
    )
    run_text_workflow(
        MODEL,
        "5",
        __doc__,
        prepare_adapter=headless_server,
        load_workflow=load_workflow,
        server_module="tianyi.platforms.MLU_590.ltx2_fluid_burst.server",
    )
