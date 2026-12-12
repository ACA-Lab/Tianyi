"""Animate an input image with LTX-2 TEAR on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/ltx2_lora_tear"


def prepare_server(work, config):
    headless_server(work, config)
    config["server_args"].extend(
        ("--disable-dynamic-vram", "--bf16-unet", "--fp16-text-enc", "--fp32-vae")
    )


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="24",
        prompt_node="5",
        copy_input=True,
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.ltx2_lora_tear.server",
    )
