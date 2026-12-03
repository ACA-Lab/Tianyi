"""Relight an outdoor scene using the separate light-direction sphere."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).parent,
        __doc__,
        image_node=("167", "174"),
        prompt_node="164",
        seed_nodes=("163",),
        save_node="176",
    )
