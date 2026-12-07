"""Colorize grayscale video on MLU590."""

from tianyi.models.ltx23_colorizer.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    headless_server(work, config)
    config["server_args"].extend(
        (
            "--fp32-vae",
            "--bf16-unet",
            "--fp16-text-enc",
            "--async-offload",
            "2",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
        )
    )


if __name__ == "__main__":
    main(prepare_server)
