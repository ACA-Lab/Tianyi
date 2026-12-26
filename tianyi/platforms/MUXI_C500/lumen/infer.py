"""Run Lumen video relighting on MetaX C500."""

from unittest.mock import patch

from transformers import utils
from transformers.utils import import_utils


def main():
    # The MACA FlashAttention extension is used by DiffSynth's Wan transformer.
    # T5 uses PyTorch attention because its FlashAttention integration needs a different API.
    with (
        patch.object(utils, "is_flash_attn_2_available", return_value=False),
        patch.object(import_utils, "is_flash_attn_2_available", return_value=False),
    ):
        from tianyi.models.lumen.infer import main as relight

        relight()


if __name__ == "__main__":
    main()
