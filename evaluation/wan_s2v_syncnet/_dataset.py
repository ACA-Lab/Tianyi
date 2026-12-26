"""Prepare the 15 fixed speech clips and portrait for the SyncNet evaluation."""

import hashlib
import json
import subprocess
import tarfile
import wave
from pathlib import Path

from torch.hub import download_url_to_file, get_dir

from evaluation.commons_portraits.data import references

FIXTURES = Path(__file__).with_name("fixtures.json")


def prepare(
    output,
    fixtures=FIXTURES,
    *,
    ffmpeg="ffmpeg",
    initial_noise_dir=None,
    synthetic_portrait=False,
):
    fixture = json.loads(fixtures.read_text())
    cache = Path(get_dir()) / "datasets" / "librispeech-test-clean.tar.gz"
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        source = fixture["archive"]
        download_url_to_file(source["url"], str(cache), hash_prefix=source["sha256"])

    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    portrait = inputs / "portrait.png"
    if synthetic_portrait:
        from evaluation.kdtalker_vbench._prepare_MUXIC500 import (
            portrait as synthetic_image,
        )

        portrait.write_bytes(synthetic_image())
    else:
        _, image = next(references(positions={fixture["portrait_position"]}))
        image.save(portrait)

    selected = {clip["source_member"] for clip in fixture["clips"]}
    with tarfile.open(cache, "r|gz") as archive:
        speech = {
            member.name: archive.extractfile(member).read()
            for member in archive
            if member.name in selected
        }
    with (output / "requests.jsonl").open("w") as requests:
        for position, clip in enumerate(fixture["clips"]):
            data = speech[clip["source_member"]]
            if hashlib.sha256(data).hexdigest() != clip["sha256"]:
                raise ValueError(f"LibriSpeech source changed: {clip['source_member']}")
            audio = inputs / f"speech-{position:02d}.wav"
            subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    "pipe:0",
                    "-c:a",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(audio),
                ],
                input=data,
                check=True,
            )
            if "window_samples" in fixture:
                with wave.open(str(audio), "rb") as source:
                    source.setpos(clip.get("start_sample", 0))
                    frames = source.readframes(fixture["window_samples"])
                with wave.open(str(audio), "wb") as target:
                    target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    target.writeframes(frames)
            request = {
                "image": str(portrait),
                "audio": str(audio),
                "prompt": clip["prompt"] if "prompt" in clip else fixture["prompt"],
                "seed": 42 + position,
                "output": str(output / "videos" / f"{position:02d}.mp4"),
            }
            if initial_noise_dir is not None:
                noise = initial_noise_dir / f"{request['seed']}.pt"
                if not noise.is_file():
                    raise FileNotFoundError(noise)
                request["initial_noise"] = str(noise)
            requests.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--initial-noise-dir", type=Path)
    parser.add_argument("--synthetic-portrait", action="store_true")
    args = parser.parse_args()
    prepare(
        Path("/outputs"),
        args.fixtures,
        ffmpeg=args.ffmpeg,
        initial_noise_dir=args.initial_noise_dir,
        synthetic_portrait=args.synthetic_portrait,
    )
