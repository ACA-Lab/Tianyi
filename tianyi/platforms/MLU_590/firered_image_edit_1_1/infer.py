"""Apply FireRed Image Edit 1.1 with Quanto INT8 on MLU590."""

import sys
from functools import partial
from pathlib import Path

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    import torch_mlu  # noqa: F401

    from tianyi.models.firered_image_edit_1_1 import infer

    infer.run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
