"""Fetch VGGSound clips in the same order as the four inference batches."""

import csv
import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

OUTPUT = Path("/outputs")
URL = "https://raw.githubusercontent.com/hche11/VGGSound/9bbc7491c054a203e53584c0065df336e1322bb7/data/vggsound.csv"
SHA256 = "c1816c00a237afa4994e873e88f56bac206cbb285fddb05c564184b9c3d6e6ce"


def clips():
    table = OUTPUT / "vggsound.csv"
    if not table.is_file():
        with urlopen(URL, timeout=60) as response:
            table.write_bytes(response.read())
    if hashlib.sha256(table.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"VGGSound CSV checksum mismatch: {table}")
    positions = [
        int(x) for x in Path(__file__).with_name("test_rows.txt").read_text().split()
    ]
    with table.open(newline="") as stream:
        rows = list(csv.reader(stream))
    for index in positions:
        video, start, label, split = rows[index]
        if split != "test":
            raise ValueError(f"VGGSound row {index} is outside the test split")
        yield index, video, int(start), label


def download(video, start, target):
    with TemporaryDirectory(dir=target.parent) as folder:
        work = Path(folder)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "yt_dlp",
                "--no-playlist",
                "--no-progress",
                "-f",
                "bestvideo[ext=mp4][height<=360]+bestaudio[ext=m4a]/best[ext=mp4]",
                "--downloader",
                "native",
                "--merge-output-format",
                "mkv",
                "-o",
                work / "source.%(ext)s",
                f"https://www.youtube.com/watch?v={video}",
            ],
            check=True,
        )
        (source,) = work.glob("source.*")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                str(float(start)),
                "-i",
                source,
                "-t",
                "10",
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                work / "clip.mp4",
            ],
            check=True,
        )
        (work / "clip.mp4").replace(target)


def main():
    videos = OUTPUT / "videos"
    videos.mkdir(exist_ok=True)
    samples = []
    for index, video, start, label in clips():
        name = f"{video}_{start:06d}"
        target = videos / f"{name}.mp4"
        if not target.is_file():
            download(video, start, target)
        samples.append((name, label, label, 42 + index))

    for batch in range(4):
        with (OUTPUT / f"batch-{batch}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "caption", "caption_cot", "seed"])
            writer.writerows(samples[batch * 25 : (batch + 1) * 25])


if __name__ == "__main__":
    main()
