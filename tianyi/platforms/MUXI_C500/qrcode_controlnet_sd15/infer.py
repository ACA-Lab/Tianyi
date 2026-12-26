"""Generate a QR-conditioned SD 1.5 image on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.qrcode_controlnet_sd15.infer",
        run_name="__main__",
        alter_sys=True,
    )
