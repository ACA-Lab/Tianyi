"""Generate a music-conditioned dance video with Wan-Dancer's two stages."""

import json
import os
import subprocess
import sys
import wave
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    model_dir = Path(__file__).resolve().parent
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text())
    if track := os.environ.get("WAN_DANCER_AUDIO"):
        config["music"]["url"] = Path(track).as_uri()
    for index, request in enumerate(requests):
        request["index"] = index
        for field in ("image", "output"):
            request[field] = str(Path(request[field]).resolve())

    weights = snapshot_download(**config["checkpoint"])
    with TemporaryDirectory(prefix="wan-dancer-", dir="/outputs") as name:
        work = Path(name)
        with urlopen(config["music"]["url"]) as response:
            source = BytesIO(response.read())
        with (
            wave.open(source) as track,
            wave.open(str(work / "music.wav"), "wb") as clip,
        ):
            clip.setparams(track.getparams())
            clip.writeframes(
                track.readframes(track.getframerate() * config["music"]["seconds"])
            )

        groups = [requests[offset::4] for offset in range(min(4, len(requests)))]
        # A fresh local process handled the final fixture in the archived 15-clip run.
        local_groups = [
            group[:-1] if group[-1] is requests[-1] else group for group in groups
        ]
        local_groups.append([requests[-1]])
        shard = work / "requests.json"
        for stage, stage_groups in (("global", groups), ("local", local_groups)):
            for group in filter(None, stage_groups):
                shard.write_text(json.dumps(group))
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc-per-node=2",
                        model_dir / "generate.py",
                        stage,
                        config_path,
                        work,
                        shard,
                    ],
                    cwd=weights,
                    check=True,
                )


if __name__ == "__main__":
    main()
