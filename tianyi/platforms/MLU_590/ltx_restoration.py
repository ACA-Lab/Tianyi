"""Use the MLU ComfyUI server settings for LTX restoration."""

from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    args = config["server_args"]
    if "--disable-cuda-malloc" in args:
        args.remove("--disable-cuda-malloc")
    args.extend(
        (
            "--bf16-unet",
            "--fp16-text-enc",
            "--disable-dynamic-vram",
            "--use-pytorch-cross-attention",
            "--disable-xformers",
        )
    )
    headless_server(work, config)
