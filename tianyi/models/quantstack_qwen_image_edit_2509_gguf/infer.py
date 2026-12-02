"""Edit an RGB image with QuantStack's Qwen-Image-Edit-2509-GGUF checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        prompt_key="prompt",
        seed_nodes=("10",),
        seed_field="seed",
        save_node="12",
    )
