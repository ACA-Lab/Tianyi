"""Edit an RGB image with jdopensource's JoyAI-Image-Edit-Plus-ComfyUI checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="41",
        prompt_node="6",
        prompt_key="prompt",
        seed_nodes=("10",),
        seed_field="seed",
        save_node="9",
    )
