"""Generate images with PrismML's 1-bit Bonsai model and native GemLite on C500."""

import os
from pathlib import Path

from tianyi.models.bonsai_gemlite import run_cli
from tianyi.models.bonsai_image_binary_4b_gemlite import infer

if __name__ == "__main__":
    os.environ["TRITON_CACHE_DIR"] = "/tmp/triton-cache"
    run_cli(Path(infer.__file__).with_name("config.json"), __doc__)
