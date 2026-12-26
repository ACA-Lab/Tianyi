"""Generate images with OpenFLUX.1 FP8."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow


def main(*, server_args=None):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        output_prefix="image",
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
