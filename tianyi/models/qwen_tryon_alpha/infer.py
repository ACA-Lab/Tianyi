"""Fit the outfit at the bottom of a stitched reference board to the person above it."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def main(*, prepare_adapter=None, server_args=None):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="170",
        prepare_adapter=prepare_adapter,
        copy_input=True,
        prompt_node="121",
        prompt_key="prompt",
        seed_nodes=("122",),
        seed_field="seed",
        save_node="116",
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
