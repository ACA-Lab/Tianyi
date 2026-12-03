"""Animate a camera push-in with Wan2.1 and the 720p motion LoRA."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="52",
        prompt_node="6",
        seed_nodes=("3",),
        seed_field="seed",
        save_node="30",
        output_key="gifs",
    )
