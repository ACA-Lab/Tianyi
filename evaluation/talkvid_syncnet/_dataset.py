"""Download and decode the 15 fixed TalkVid video and audio pairs."""

import csv
import json
import subprocess
from pathlib import Path

from huggingface_hub import hf_hub_download

DATASET = {
    "repo_id": "FreedomIntelligence/TalkVid",
    "repo_type": "dataset",
    "revision": "11145b122686d7c4d5f7f9294564dd5b467378a7",
}


def prepare(output):
    with Path(__file__).with_name("fixtures.csv").open() as stream:
        clips = list(csv.DictReader(stream))
    requests = []
    for position, row in enumerate(clips):
        directory = output / f"{position:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        image, audio = directory / "face.png", directory / "audio.wav"
        for key, path, options in (
            ("video", image, ["-frames:v", "1"]),
            ("audio", audio, ["-ar", "16000", "-ac", "1"]),
        ):
            source = hf_hub_download(**DATASET, filename=row[key])
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", source, *options, path],
                check=True,
            )
        requests.append(
            {
                "test_row": int(row["test_row"]),
                "image": str(image),
                "audio": str(audio),
                "output": str(directory / "generated.mp4"),
                "seed": 42 + position,
            }
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


if __name__ == "__main__":
    prepare(Path("/outputs"))
