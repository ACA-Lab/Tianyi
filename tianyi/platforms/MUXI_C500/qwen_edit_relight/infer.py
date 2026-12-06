"""Edit an image with Qwen Image Edit 2509 Relight on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli


def main():
    from diffusers.utils import import_utils as diffusers_imports
    from transformers.utils import import_utils as transformers_imports

    # Use the PyTorch attention path from the accepted C500 run.
    diffusers_imports._flash_attn_available = False
    transformers_imports._flash_attn_2_available = False

    from tianyi.models.qwen_edit_relight import infer

    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
