"""Generate HuMo videos on MetaX C500."""

import os
from importlib import import_module
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from unittest.mock import patch

from transformers import utils

from tianyi.models.humo_1_7b.infer import main

if __name__ == "__main__":
    if find_spec("triton") is None:
        # Whisper's optional rotary helper imports FlashAttention through Triton.
        with patch.object(utils, "is_flash_attn_2_available", return_value=False):
            import_module("transformers.modeling_flash_attention_utils")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29473")
    with TemporaryDirectory(dir="/outputs") as cache:
        os.environ.setdefault("NUMBA_CACHE_DIR", cache)
        main()
