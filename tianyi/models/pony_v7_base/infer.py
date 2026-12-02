"""Generate images with the Pony V7 checkpoint and its separate Qwen encoder and VAE."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        output_prefix="image",
    )
