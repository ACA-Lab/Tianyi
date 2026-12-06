"""Run UMO for OmniGen2 on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.utils import import_utils as diffusers_imports
from transformers import utils as transformers_utils

from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).parents[3] / "models/umo_omnigen2/config.json"


def swiglu(x, y):
    gate = x.float()
    return (gate * y.float() / (1 + torch.exp(-gate))).to(x.dtype)


def main():
    # Preserve OmniGen2's direct FlashAttention calls while omitting optional CUDA extensions.
    with (
        patch.object(diffusers_imports, "_flash_attn_available", False),
        patch.object(
            transformers_utils, "is_flash_attn_2_available", return_value=False
        ),
        patch.object(
            transformers_utils.import_utils,
            "is_flash_attn_2_available",
            return_value=False,
        ),
    ):
        from omnigen2.models.transformers import block_lumina2

        from tianyi.models.umo_omnigen2.infer import edit, load_pipeline

        with patch.object(block_lumina2, "swiglu", swiglu):
            run_cli(load_pipeline, edit, CONFIG, __doc__)


if __name__ == "__main__":
    main()
