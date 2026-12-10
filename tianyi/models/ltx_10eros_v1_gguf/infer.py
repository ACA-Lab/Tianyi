"""Animate an image with LTX 2.3 10Eros v1 GGUF."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video


def main(*, extra_server_args=()):
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="7",
        prompt_node="4",
        copy_input=True,
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
