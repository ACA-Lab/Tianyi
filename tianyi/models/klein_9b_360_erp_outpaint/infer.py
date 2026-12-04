"""Outpaint a projected ERP reference with FLUX.2 Klein Base 9B FP8."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="69",
        prompt_node="6",
        seed_nodes=("31",),
        seed_field="seed",
        save_node="66",
        copy_input=True,
    )
