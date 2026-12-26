"""Animate an image with the Wan2.1 Cyberpunk Realistic LoRA on MLU590."""

from tianyi.models.comfy_video import encode_ffv1
from tianyi.platforms.MLU_590.comfy_ltx import headless_server
from tianyi.platforms.MLU_590.wan_gguf import run_i2v


def prepare_server(work, config):
    headless_server(work, config)
    config["server_args"].extend(("--fp16-unet", "--bf16-vae"))


if __name__ == "__main__":
    run_i2v(
        "wan21_cyberpunk_realistic",
        __doc__,
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.wan21_cyberpunk_realistic.server",
        image_node="4",
        prompt_node="5",
        copy_input=True,
        seed_nodes=("10",),
        seed_field="seed",
        save_node="12",
        encode=encode_ffv1,
    )
