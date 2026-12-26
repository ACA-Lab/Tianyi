"""Generate with the Wan2.2 T2V A14B high- and low-noise Q3_K_S experts."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video
from tianyi.models.ltxv_webp import encode_webp_h264


def main(*, ffmpeg="/opt/tianyi/ffmpeg44/bin/ffmpeg", extra_server_args=()):
    run_text_to_video(
        Path(__file__).resolve().parent,
        "5",
        __doc__,
        seed_nodes=("10", "11"),
        save_node="13",
        encode=partial(
            encode_webp_h264,
            fps=16,
            faststart=True,
            ffmpeg=ffmpeg,
        ),
        extra_server_args=extra_server_args,
    )


if __name__ == "__main__":
    main()
