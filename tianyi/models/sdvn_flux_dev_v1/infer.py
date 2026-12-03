"""Generate images with the StableDiffusionVN FLUX Dev v1 checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "69",
        __doc__,
        seed_nodes=("44",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
    )
