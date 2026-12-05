"""Animate a reference portrait with the LTX Best Face ID adapter."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="12",
        prompt_node="5",
        seed_nodes=("14",),
        save_node="23",
        copy_input=True,
    )
