"""Animate a reference image with LTX 2.3 10Eros v1 GGUF on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx_10eros_v1_gguf"


def prepare_server(work, config):
    prepare_gguf_server(work, config)
    config["server_args"].extend(
        (
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-triton-backend",
        )
    )


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="7",
        prompt_node="4",
        copy_input=True,
        prepare_adapter=prepare_server,
    )
