"""Generate images with the Z-Image Q4_K_S checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "8",
        __doc__,
        seed_nodes=("10",),
        seed_field="seed",
        save_node="18",
        output_prefix="image",
    )
