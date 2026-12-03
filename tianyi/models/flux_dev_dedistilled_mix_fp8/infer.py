"""Generate images with the Dedistilled Mix Tuned FLUX Dev FP8 checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("7",),
        save_node="13",
        output_prefix="image",
    )
