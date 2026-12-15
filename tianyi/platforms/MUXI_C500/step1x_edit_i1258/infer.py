"""Run Step1X-Edit i1258 on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    os.environ["TORCHDYNAMO_DISABLE"] = "1"

    import transformers

    transformers.utils.import_utils.is_flash_attn_2_available = lambda: False
    transformers.utils.is_flash_attn_2_available = lambda: False

    from tianyi.models.step1x_edit_i1258 import infer

    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
