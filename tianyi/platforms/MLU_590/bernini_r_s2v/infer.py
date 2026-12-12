"""Animate a portrait with Bernini-R-S2V on MLU590."""

from tianyi.models.bernini_r_s2v.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare(work, config):
    headless_server(work, config)
    config["server_args"].extend(
        (
            "--disable-dynamic-vram",
            "--disable-cuda-malloc",
            "--disable-fast-disk",
            "--async-offload",
            "2",
            "--use-pytorch-cross-attention",
            "--disable-xformers",
            "--fp16-text-enc",
            "--bf16-vae",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-WanBerniniS2V_v2",
        )
    )


if __name__ == "__main__":
    main(
        prepare_server=prepare,
        server_module="tianyi.platforms.MLU_590.bernini_r_s2v.server",
    )
