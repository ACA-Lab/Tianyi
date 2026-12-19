"""Prepare the frozen four-second HDTF inputs from their published URLs."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.zip_members import file_hash

FIXTURES = Path(__file__).with_name("fixtures.json")
FFMPEG = "/opt/tianyi/ffmpeg44/bin/ffmpeg"
PORTRAIT = "reference_first_frame.png"
AUDIO = "audio_16k_mono.wav"


def prepare_clip(row, output):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="sonic-hdtf-") as directory:
        work = Path(directory)
        raw = work / "source.mkv"
        start, end = row["seconds"]
        subprocess.run(
            [
                "/opt/tianyi/sonic/download/bin/yt-dlp",
                "--no-playlist",
                "--format",
                f"bestvideo[height={row['height']}]+bestaudio",
                "--download-sections",
                f"*{start:.3f}-{end:.3f}",
                "--force-keyframes-at-cuts",
                "--merge-output-format",
                "mkv",
                "--ffmpeg-location",
                FFMPEG,
                "--output",
                raw,
                row["url"],
            ],
            check=True,
        )
        x, width, y, height = row["crop"]
        base = [FFMPEG, "-nostdin", "-v", "error", "-y", "-i", raw, "-t", "4"]
        gt = work / "crop.mp4"
        subprocess.run(
            base
            + [
                "-map",
                "0:v:0",
                "-vf",
                f"crop={width}:{height}:{x}:{y},scale=512:512:flags=lanczos,fps=25",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                gt,
            ],
            check=True,
        )
        subprocess.run(
            base
            + [
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                output / AUDIO,
            ],
            check=True,
        )
        subprocess.run(
            [
                FFMPEG,
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                gt,
                "-frames:v",
                "1",
                output / PORTRAIT,
            ],
            check=True,
        )


def prepare(output, use_prepared):
    with (output / "requests.jsonl").open("w") as requests:
        for row in json.loads(FIXTURES.read_text()):
            sample = output / "inputs" / row["id"]
            image, audio = sample / PORTRAIT, sample / AUDIO
            if not use_prepared and not (image.is_file() and audio.is_file()):
                prepare_clip(row, sample)
            if (
                file_hash(image) != row["image_sha256"]
                or file_hash(audio) != row["audio_sha256"]
            ):
                raise ValueError(
                    f"{row['clip_id']}: inputs differ from the archived clip"
                )
            requests.write(
                json.dumps(
                    dict(
                        image=str(image),
                        audio=str(audio),
                        seed=row["seed"],
                        output=str(output / "videos" / f"{row['id']}.mp4"),
                    )
                )
                + "\n"
            )
