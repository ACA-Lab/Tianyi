"""Upscale a still image 4× with the six-block SeedVR2 workflow on MLU590."""

from tianyi.models.seedvr2_1p4b.infer import main
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare_server(work, config):
    config["server_args"].extend(
        (
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-SeedVR2-1.4B",
            "--fp16-vae",
        )
    )
    headless_server(work, config)


if __name__ == "__main__":
    main(prepare=prepare_server)
