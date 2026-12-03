"""Generate images with the Stable Diffusion 3.5 Large Turbo F16."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
    )
