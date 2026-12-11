"""Animate an image with the 10Eros v1.4 LTX-2.3 ConvRot checkpoint."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow


def main(*, extra_server_args=()):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="8",
        prompt_node="4",
        seed_nodes=("14",),
        save_node="23",
        copy_input=True,
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
