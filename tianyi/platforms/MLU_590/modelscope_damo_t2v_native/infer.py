"""Generate text-to-video clips with the native ModelScope DAMO pipeline."""

import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision


def restore_storage(storage, location):
    target = "mlu:0" if location.startswith("cuda") else location
    return torch.serialization.default_restore_location(storage, target)


def load_pipeline(root, checksums):
    from modelscope.pipelines import pipeline

    for file, expected in checksums.items():
        with (root / file).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {file}")

    load = torch.load

    def load_checkpoint(*args, **kwargs):
        # The released VAE contains a legacy Lightning checkpoint.
        kwargs.setdefault("weights_only", False)
        kwargs.setdefault("map_location", restore_storage)
        return load(*args, **kwargs)

    torch.load = load_checkpoint
    try:
        return pipeline("text-to-video-synthesis", str(root))
    finally:
        torch.load = load


def generate_videos(root, requests, checksums):
    set_precision()
    pipe = load_pipeline(root, checksums)
    for row in requests:
        output = Path(row["output"]).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with torch.random.fork_rng(devices=[0], device_type="mlu"):
            torch.manual_seed(row["seed"])
            pipe({"text": row["prompt"]}, output_video=str(output))


def main():
    requests = read_requests(__doc__)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/modelscope_damo_t2v_native/config.json"
    )
    checkpoint = json.loads(config.read_text())["checkpoint"]
    options = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.set_num_threads(4)
    root = Path(snapshot_download(**checkpoint))
    generate_videos(root, requests, options["sha256"])


if __name__ == "__main__":
    main()
