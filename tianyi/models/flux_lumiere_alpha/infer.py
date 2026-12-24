"""Generate an image with Lumière Alpha and the author's Euler Beta workflow."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def run(**options):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "408",
        __doc__,
        seed_nodes=("25",),
        save_node="358",
        output_prefix="image",
        **options,
    )


if __name__ == "__main__":
    run()
