"""Edit an image with the 1038lab FP8 checkpoint on MetaX C500."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_image_edit_2511_fp8 import infer

if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
