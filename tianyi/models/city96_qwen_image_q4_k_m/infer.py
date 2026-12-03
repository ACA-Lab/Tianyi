"""Generate images with City96 Qwen-Image Q4_K_M."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "100",
        __doc__,
        seed_nodes=("95",),
        seed_field="seed",
        save_node="102",
        output_prefix="image",
    )
