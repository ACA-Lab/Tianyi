"""Animate an image with the Sulphur 2 Base Q4_K_M audiovisual workflow."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="67",
        prompt_node="29",
        prompt_key="value",
        seed_nodes=("2",),
        save_node="45",
    )
