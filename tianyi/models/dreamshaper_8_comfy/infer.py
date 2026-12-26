"""Generate images with DreamShaper 8 (ComfyUI) through ComfyUI."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main():
    run_text_workflow(
        Path(__file__).resolve().parent,
        "3",
        __doc__,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        output_prefix="image",
    )


if __name__ == "__main__":
    main()
