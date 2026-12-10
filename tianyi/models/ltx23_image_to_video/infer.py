"""Generate video with LTX 2.3 Image to Video."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video


def main(*, server_args=None):
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="9100",
        prompt_node="5",
        server_args=server_args,
    )


if __name__ == "__main__":
    main()
