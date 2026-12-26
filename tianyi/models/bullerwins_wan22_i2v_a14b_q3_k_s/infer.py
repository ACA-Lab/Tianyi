"""Generate a video with Bullerwins Wan2.2 I2V A14B Q3_K_S."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp


def main(*, extra_server_args=()):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="14",
        prompt_node="5",
        seed_nodes=("10",),
        seed_field="noise_seed",
        save_node="13",
        encode=partial(encode_webp, fps=16),
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
