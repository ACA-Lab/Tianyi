"""Animate a reference image with LingBot 1.3B on MetaX C500."""

from tianyi.models.lingbot_13b_comfy.infer import main

if __name__ == "__main__":
    main(
        ffmpeg="/opt/tianyi/ffmpeg44/bin/ffmpeg",
        extra_server_args=("--disable-dynamic-vram",),
    )
