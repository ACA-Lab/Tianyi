"""Animate a reference image with Lora-Daddy's LTX-2.3 transition LoRA."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server


def prepare_server(work, config):
    prepare_native_server(work, config)
    (work / "custom_nodes/transition.py").symlink_to(
        Path(__file__).with_name("nodes.py")
    )


if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="7",
        prompt_node="4",
        copy_input=True,
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.ltx23_style_server",
    )
