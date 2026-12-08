"""Generate an image with the mixed FP8 Krea 2 Turbo HD checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main():
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="krea",
    )


if __name__ == "__main__":
    main()
