"""Generate a video with LTX-2.3 Distilled NVFP4 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_distilled_nvfp4"


def prepare_server(work, config):
    prepare_native_server(work, config)
    config["server_args"].extend(("--bf16-unet", "--fp16-text-enc"))


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("12",),
        save_node="21",
    )
