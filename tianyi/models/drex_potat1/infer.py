"""Generate Potat1 clips with the native ModelScope checkpoint."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__)
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download

    from tianyi.models.modelscope_t2v_native import generate_videos

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = Path(snapshot_download(**config["base"]))
    checkpoint = Path(hf_hub_download(**config["checkpoint"]))
    torch.set_num_threads(8)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for filename in config["base"]["allow_patterns"]:
            (root / filename).symlink_to(base / filename)
        (root / checkpoint.name).symlink_to(checkpoint)
        generate_videos(root, requests)


if __name__ == "__main__":
    main()
