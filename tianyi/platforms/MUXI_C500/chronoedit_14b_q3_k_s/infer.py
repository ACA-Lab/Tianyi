"""Generate a five-frame ChronoEdit transition on MetaX C500."""

from tianyi.models.chronoedit_14b_q3_k_s.infer import main

if __name__ == "__main__":
    main(
        ffmpeg="/opt/tianyi/ffmpeg42/bin/ffmpeg",
        server_args=("--disable-dynamic-vram", "--use-pytorch-cross-attention"),
    )
