"""Animate a reference with the LTX-Video 0.9.7 Dev Q4_K_M transformer."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="1206",
        prompt_node="6",
        seed_nodes=("1507",),
        save_node="1336",
        output_key="gifs",
    )
