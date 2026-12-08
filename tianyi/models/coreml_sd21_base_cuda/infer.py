"""Generate images with the CUDA SD 2.1 Base checkpoint through ComfyUI."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main():
    run_text_workflow(
        Path(__file__).resolve().parent,
        "2",
        __doc__,
        seed_nodes=("5",),
        seed_field="seed",
        save_node="7",
        output_prefix="image",
    )


if __name__ == "__main__":
    main()
