"""Generate images from pose maps with SDXL OpenPose on MetaX C500."""

from pathlib import Path

from diffusers.utils import import_utils

from tianyi.models.image_to_image import run_cli


def main():
    # The validated C500 runtime uses PyTorch attention for SDXL ControlNet.
    import_utils._flash_attn_available = False
    from tianyi.models.thibaud_openpose_sdxl import infer

    run_cli(
        infer.load_controlnet,
        infer.generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
