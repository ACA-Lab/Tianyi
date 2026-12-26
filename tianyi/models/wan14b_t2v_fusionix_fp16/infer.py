"""Generate a video with Wan14B T2V FusioniX FP16."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp


def main(*, extra_server_args=()):
    run_text_workflow(
        Path(__file__).resolve().parent,
        "5",
        __doc__,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=partial(encode_webp, fps=16),
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
