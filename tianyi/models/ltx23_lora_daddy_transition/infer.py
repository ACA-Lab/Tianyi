"""Animate a reference image with Lora-Daddy's LTX 2.3 transition LoRA."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="7",
        prompt_node="4",
        copy_input=True,
    )
