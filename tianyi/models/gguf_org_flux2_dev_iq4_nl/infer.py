"""Generate images with FLUX.2-dev IQ4_NL."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "6",
        __doc__,
        seed_nodes=("25",),
        seed_field="noise_seed",
        save_node="9",
        output_prefix="image",
    )
