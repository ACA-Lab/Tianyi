"""Generate images with FLUX.1 Dev scaled FP8."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        output_prefix="image",
    )
