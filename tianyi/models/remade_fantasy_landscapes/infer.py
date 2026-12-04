"""Animate a source image with the Wan2.1 Fantasy Landscapes adapter."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="18",
        prompt_node="16",
        prompt_key="positive_prompt",
        seed_nodes=("27",),
        seed_field="seed",
        save_node="48",
        output_key="gifs",
        copy_input=True,
    )
