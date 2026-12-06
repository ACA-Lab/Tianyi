"""Generate images with the author's Raena Qwen-Image workflow."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).parent,
        "7",
        __doc__,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="12",
        output_prefix="raena",
    )
