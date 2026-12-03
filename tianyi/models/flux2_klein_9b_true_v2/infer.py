"""Edit an RGB image with wikeeyang's Flux2-Klein-9B-True-V2 checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="385",
        prompt_node="407",
        prompt_key="text",
        seed_nodes=("439",),
        seed_field="noise_seed",
        save_node="999",
    )
