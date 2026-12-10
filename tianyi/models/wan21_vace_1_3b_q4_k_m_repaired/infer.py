"""Generate subject-conditioned clips with the repaired Wan2.1 VACE 1.3B Q4_K_M."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp_h264

from .checkpoint import prepare_checkpoint


def main(extra_server_args=()):
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        copy_input=True,
        image_node="6",
        prompt_node="4",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=partial(encode_webp_h264, fps=16),
        prepare_adapter=prepare_checkpoint,
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
