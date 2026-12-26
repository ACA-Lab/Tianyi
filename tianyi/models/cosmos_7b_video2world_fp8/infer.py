"""Generate a video with Cosmos 7B Video2World FP8."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp


def main(extra_server_args=()):
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="84",
        prompt_node="42",
        seed_nodes=("3",),
        seed_field="seed",
        save_node="69",
        encode=partial(encode_webp, fps=24),
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
