"""Generate a video with ATI from an image, a prompt and point tracks."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import parse_video_requests

MODEL = Path(__file__).resolve().parent
AUTHOR_TRACK = Path("/opt/tianyi/ati/examples/tracks/fish.pth")


def main(*, gpu_count=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, default=AUTHOR_TRACK)
    args, requests = parse_video_requests(parser, image_conditioned=True)
    config = json.loads((MODEL / "config.json").read_text())
    if gpu_count is None:
        gpu_count = config["gpu_count"]
    weights = Path(snapshot_download(**config["checkpoint"])).resolve()
    components = Path(snapshot_download(**config["wan_components"])).resolve()

    with TemporaryDirectory(prefix="ati-") as temp:
        directory = Path(temp)
        checkpoint = directory / "checkpoint"
        checkpoint.mkdir()
        for source, spec in ((weights, "checkpoint"), (components, "wan_components")):
            for pattern in config[spec]["allow_patterns"]:
                for entry in source.glob(pattern):
                    link = checkpoint / entry.relative_to(source)
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(entry)
        manifest = directory / "requests.json"
        for request in requests:
            request.setdefault("track", args.track)
        manifest.write_text(json.dumps(requests, default=str), encoding="utf-8")
        launcher = (
            [
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={gpu_count}",
            ]
            if gpu_count > 1
            else []
        )
        subprocess.run(
            [
                sys.executable,
                *launcher,
                "-m",
                "tianyi.models.ati._sample",
                checkpoint,
                manifest,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
