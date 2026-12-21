"""Restore an underexposed clip with LTX-2.3 Black Magic on MetaX C500."""

import json
from pathlib import Path

from tianyi.models.ltx_video_edit import run_cli

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx23_black_magic"
SERVER_ARGS = [
    *json.loads((MODEL_DIR / "config.json").read_text())["server_args"],
    "--disable-cuda-malloc",
    "--async-offload",
    "2",
    "--disable-dynamic-vram",
    "--extra-model-paths-config",
    str(Path(__file__).with_name("nodes.yaml")),
    "--disable-all-custom-nodes",
    "--whitelist-custom-nodes",
    "LTXVideoDecode",
    "black_magic.py",
]

if __name__ == "__main__":
    run_cli(MODEL_DIR, __doc__, server_args=SERVER_ARGS)
