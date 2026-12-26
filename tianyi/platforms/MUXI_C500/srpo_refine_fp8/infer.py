"""Generate images with the SRPO Refine FP8 workflow on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "455",
        __doc__,
        seed_nodes=("110",),
        seed_field="seed",
        save_node="559",
        output_prefix="image",
    )
