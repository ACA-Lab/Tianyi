"""Download and transcode the frozen CREMA-D test clips."""

import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

FIXTURE = Path(__file__).with_name("fixtures.csv")
MEDIA = "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/1658cd342dff90010aa843eaeebd53610a08b1dc"


def fetch(source, expected, target):
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return
    with urlopen(f"{MEDIA}/{source}", timeout=90) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"CREMA-D source bytes changed for {source}")
    target.write_bytes(data)


def prepare_clip(raw, processed, row, ffmpeg):
    clip = row["clip_id"]
    video = raw / f"{clip}.flv"
    audio = raw / f"{clip}.wav"
    fetch(f"VideoFlash/{video.name}", row["video_sha256"], video)
    fetch(f"AudioWAV/{audio.name}", row["audio_sha256"], audio)
    target = processed / f"{clip}.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            video,
            "-an",
            "-vf",
            "fps=25",
            "-c:v",
            "libx264",
            "-threads:v",
            "11",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            target,
        ],
        check=True,
    )
    return target, audio


def main(output, ffmpeg="ffmpeg"):
    raw = output / "raw"
    processed = output / "source_videos"
    for directory in (raw, processed):
        directory.mkdir(parents=True, exist_ok=True)
    with FIXTURE.open(newline="") as file:
        rows = list(csv.DictReader(file))
    with ThreadPoolExecutor(max_workers=4) as pool:
        samples = list(
            pool.map(lambda row: prepare_clip(raw, processed, row, ffmpeg), rows)
        )
    with (output / "requests.jsonl").open("w") as file:
        for position, (video, audio) in enumerate(samples):
            request = {
                "clip_id": video.stem,
                "video": str(video),
                "audio": str(audio),
                "output": str(output / "videos" / video.name),
                "seed": 42 + position,
            }
            file.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    main(Path("/outputs"), parser.parse_args().ffmpeg)
