"""Upscale a 17-frame video with LTX-2.3 IC-LoRA on MetaX C500."""

from tianyi.models.comfy_video import comfy_server
from tianyi.models.ltx23_pixel_upscaler import infer


def c500_server(work, args):
    return comfy_server(
        work,
        [
            *args,
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "davis_guide",
        ],
    )


if __name__ == "__main__":
    infer.comfy_server = c500_server
    infer.main()
