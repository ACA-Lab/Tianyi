"""Animate a reference image with LTX-2 IC-LoRA Detailer."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="24",
        prompt_node="5",
        copy_input=True,
    )
