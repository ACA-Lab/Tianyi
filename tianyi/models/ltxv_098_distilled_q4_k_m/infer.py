"""Animate an image with the two-stage LTX-Video 0.9.8 Q4_K_M workflow."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="1206",
        prompt_node="6",
        seed_nodes=("1507",),
        save_node="1599",
        output_key="gifs",
    )
