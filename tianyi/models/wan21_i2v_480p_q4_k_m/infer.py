"""Generate a video with Wan2.1 I2V 480p Q4_K_M."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp


def main(*, extra_server_args=()):
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=partial(encode_webp, fps=16),
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
