"""Generate a video with Wan2.2 TI2V 5B Turbo Q3_K_L."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="7",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="12",
    )
