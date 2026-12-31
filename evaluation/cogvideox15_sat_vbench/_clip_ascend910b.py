"""Check SAT output length and cut the scoring clips with FFmpeg 4.4."""

import json
from pathlib import Path

import av

from ._clip import OUTPUT, trim


def main():
    videos = OUTPUT / "videos"
    videos.mkdir(exist_ok=True)
    for line in (OUTPUT / "requests.jsonl").read_text().splitlines():
        native = Path(json.loads(line)["output"])
        with av.open(str(native)) as container:
            frames = sum(1 for _ in container.decode(video=0))
            if frames != 20 or container.streams.video[0].average_rate != 16:
                raise ValueError(f"Expected 20 frames at 16 fps in {native.name}")
        trim(native, videos / native.name, "/opt/ffmpeg44/bin/ffmpeg")


if __name__ == "__main__":
    main()
