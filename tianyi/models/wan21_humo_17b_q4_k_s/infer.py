"""Generate image-conditioned videos with Wan2.1 HuMo 17B Q4_K_S."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("11",),
        save_node="14",
        copy_input=True,
    )
