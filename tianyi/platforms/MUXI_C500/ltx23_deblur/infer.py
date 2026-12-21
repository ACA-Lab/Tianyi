"""Restore a 33-frame sequence with LTX-2.3 Deblur on MetaX C500."""

from pathlib import Path

from tianyi.models import comfy_video
from tianyi.models.ltx23_deblur.infer import main

comfy_server = comfy_video.comfy_server


def c500_server(work, args):
    return comfy_server(
        work,
        [
            *args,
            "--disable-dynamic-vram",
            "--extra-model-paths-config",
            str(Path(__file__).with_name("nodes.yaml")),
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "deblur",
            "deblur_c500.py",
        ],
    )


if __name__ == "__main__":
    comfy_video.comfy_server = c500_server
    main()
