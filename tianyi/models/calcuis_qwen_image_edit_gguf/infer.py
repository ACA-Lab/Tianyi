"""Edit an RGB image with calcuis's qwen-image-edit-gguf checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="78",
        prompt_node="76",
        prompt_key="prompt",
        seed_nodes=("3",),
        seed_field="seed",
        save_node="60",
    )
