"""Edit an RGB image with QuantStack's FLUX.2-Klein-9B-KV-GGUF checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="5",
        prompt_node="8",
        prompt_key="text",
        seed_nodes=("13",),
        seed_field="noise_seed",
        save_node="19",
    )
