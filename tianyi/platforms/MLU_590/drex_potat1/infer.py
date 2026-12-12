"""Generate videos with the DREX Potat1 denoiser on MLU590."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.modelscope_damo_t2v_native.infer import generate_videos


def main():
    requests = read_requests(__doc__)
    config = Path(__file__).resolve().parents[3] / "models/drex_potat1/config.json"
    sources = json.loads(config.read_text())
    options = json.loads(Path(__file__).with_name("config.json").read_text())
    base = Path(snapshot_download(**sources["base"]))
    denoiser = Path(hf_hub_download(**sources["checkpoint"]))
    torch.set_num_threads(8)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for filename in sources["base"]["allow_patterns"]:
            (root / filename).symlink_to(base / filename)
        (root / denoiser.name).symlink_to(denoiser)
        generate_videos(root, requests, options["sha256"])


if __name__ == "__main__":
    main()
