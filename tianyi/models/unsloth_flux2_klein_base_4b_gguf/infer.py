"""Edit an RGB image with unsloth's FLUX.2-klein-base-4B-GGUF checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="76",
        prompt_node="74",
        prompt_key="text",
        seed_nodes=("73",),
        seed_field="noise_seed",
        save_node="9",
        copy_input=True,
    )
