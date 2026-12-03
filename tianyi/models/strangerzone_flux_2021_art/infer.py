"""Generate images with the 2021 Art adapter from the FLUX Ultimate LoRA Collection."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "3",
        __doc__,
        seed_nodes=("5",),
        seed_field="seed",
        save_node="7",
        output_prefix="image",
    )
