"""Generate images with Calcuis Lumina 2 Q4_K_M."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "6",
        __doc__,
        seed_nodes=("3",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
    )
