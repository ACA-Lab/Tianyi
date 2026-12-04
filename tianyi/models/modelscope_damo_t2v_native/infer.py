"""Generate 16-frame clips using the native ModelScope 1.4.2 pipeline."""

import json
from pathlib import Path

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    from huggingface_hub import snapshot_download

    from tianyi.models.modelscope_t2v_native import generate_videos

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    generate_videos(snapshot_download(**config["checkpoint"]), requests)


if __name__ == "__main__":
    main()
