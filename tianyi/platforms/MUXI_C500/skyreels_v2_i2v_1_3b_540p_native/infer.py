"""Run the native SkyReels V2 image-to-video pipeline on MetaX C500."""

import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

from tianyi.models.skyreels_native import generate
from tianyi.models.skyreels_v2_i2v_1_3b_540p_native import infer

if __name__ == "__main__":
    config = Path(infer.__file__).with_name("config.json")
    checkpoint = json.loads(config.read_text())["checkpoint"]
    # The native CLIP loader also opens the XLM-R tokenizer.
    snapshot_download(
        checkpoint["repo_id"],
        revision=checkpoint["revision"],
        allow_patterns="xlm-roberta-large/*",
    )
    os.environ["TIANYI_SKYREELS_ROOT"] = str(Path(__file__).parent)
    generate(config)
