"""Animate a reference image with Singularity LTX-2.3 OmniCine V1 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/singularity_ltx23_omnicine"


def prepare_server(work, config):
    headless_server(work, config)
    config["server_args"].remove("--disable-cuda-malloc")


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="24",
        prompt_node="5",
        copy_input=True,
        prepare_adapter=prepare_server,
    )
