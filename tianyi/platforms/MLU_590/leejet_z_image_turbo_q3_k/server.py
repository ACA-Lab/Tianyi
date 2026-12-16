"""Run the Q3_K workflow with FP16 text encoding and a BF16 VAE."""

import sys

from tianyi.platforms.MLU_590.comfy_z_image_server import run

if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    sys.argv.extend(
        [
            "--fp16-text-enc",
            "--bf16-vae",
            "--disable-dynamic-vram",
            "--disable-cuda-malloc",
            "--use-pytorch-cross-attention",
            "--disable-xformers",
        ]
    )
    run()
