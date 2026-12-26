"""Generate a video with HunyuanVideo I2V Q4_1."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp


def run(*, prepare_adapter=None, server_module=None, extra_server_args=()):
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        prepare_adapter=prepare_adapter,
        extra_server_args=extra_server_args,
        server_module=server_module,
        image_node="4",
        prompt_node="7",
        seed_nodes=("12",),
        seed_field="noise_seed",
        save_node="17",
        encode=partial(encode_webp, fps=24),
        prompt_key="prompt",
    )


if __name__ == "__main__":
    run()
