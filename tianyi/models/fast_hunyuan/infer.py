"""Sample FastHunyuan clips with Tencent’s original HunyuanVideo implementation."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download

from tianyi.models.hunyuan_native import generate_clips
from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    root = Path(snapshot_download(**config["checkpoint"]))
    generate_clips(root, config["sampling"], requests, config["fps"])


if __name__ == "__main__":
    main()
