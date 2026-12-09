"""Generate a MistoLine SDXL image from Canny edges on MetaX C500."""

from pathlib import Path

from diffusers.utils import import_utils

from tianyi.models.image_to_image import run_cli


def main():
    # The MetaX FlashAttention package lacks the Diffusers private bindings.
    import_utils._flash_attn_available = False
    from tianyi.models.mistoline_sdxl import infer

    run_cli(
        infer.load_pipeline,
        infer.generate,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
