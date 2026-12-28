import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

FIXTURE = Path(__file__).with_name("fixtures.json")
YT_DLP = "/opt/tianyi/sonic/download/bin/yt-dlp"
FORMAT = "bestvideo[ext=mp4][height<=360]+bestaudio[ext=m4a]/best[ext=mp4]"


def download_clip(sample, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        directory = Path(temporary)
        subprocess.run(
            [
                YT_DLP,
                "--force-ipv4",
                "--no-playlist",
                "-f",
                FORMAT,
                "--merge-output-format",
                "mkv",
                "-o",
                str(directory / "source.%(ext)s"),
                f"https://www.youtube.com/watch?v={sample['youtube_id']}",
            ],
            check=True,
        )
        source = next(directory.glob("source.*"))
        clip = directory / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-ss",
                str(sample["start_seconds"]),
                "-i",
                str(source),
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
                str(clip),
            ],
            check=True,
        )
        clip.replace(output)


def main(
    inference_module="tianyi.models.thinksound.infer",
    score_device="cuda:0",
    *,
    verify_clips=False,
):
    parser = argparse.ArgumentParser(
        description="Generate and score the frozen ThinkSound VGGSound subset."
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--input-dir",
        required=verify_clips,
        type=Path,
        help="Directory containing prepared videos named by fixture ID.",
    )
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    inputs = args.input_dir.resolve() if args.input_dir else work_dir / "videos"
    generated = work_dir / "audio"
    samples = json.loads(FIXTURE.read_text(encoding="utf-8"))["samples"]
    requests = []
    for sample in samples:
        sample_id = sample["id"]
        video = inputs / f"{sample_id}.mp4"
        if args.input_dir is None and not video.is_file():
            download_clip(sample, video)
        if (
            verify_clips
            and hashlib.sha256(video.read_bytes()).hexdigest() != sample["clip_sha256"]
        ):
            raise ValueError(f"Video differs from the VGGSound fixture: {video}")
        requests.append(
            {
                "video": str(video),
                "caption": sample["label"],
                "seed": 42 + sample["position"],
                "output": str(generated / f"{sample_id}.wav"),
            }
        )

    for start in range(0, len(requests), 25):
        manifest = work_dir / f"requests_{start:02d}.jsonl"
        manifest.write_text(
            "".join(json.dumps(row) + "\n" for row in requests[start : start + 25]),
            encoding="utf-8",
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                inference_module,
                "--requests",
                str(manifest),
            ],
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.vggsound_thinksound.score",
            "--audio-dir",
            str(generated),
            "--output",
            str(work_dir / "scores.json"),
            "--device",
            score_device,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
