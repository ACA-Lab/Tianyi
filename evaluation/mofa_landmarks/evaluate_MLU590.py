"""Generate and score the 15 Wikimedia Commons clips used for MOFA Hybrid."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "scripts/run_mlu590.sh"
FIXTURES = Path(__file__).with_name("fixtures.json")
RESIZE = "fps=25,scale=512:512:force_original_aspect_ratio=decrease,pad=512:512:(ow-iw)/2:(oh-ih)/2"


def prepare(output):
    fixtures = json.loads(FIXTURES.read_text())
    sources = output / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    for source in fixtures["sources"]:
        url = source["source_url"]
        filename = Path(urlsplit(url).path).name
        cached = sources / unquote(filename)
        if not cached.is_file():
            pending = cached.with_suffix(".partial")
            subprocess.run(
                [
                    "curl",
                    "-fLSs",
                    "-A",
                    "Tianyi MOFA evaluation",
                    "-o",
                    pending,
                    f"https://commons.wikimedia.org/wiki/Special:Redirect/file/{filename}",
                ],
                check=True,
            )
            checksum = hashlib.sha1()
            with pending.open("rb") as input_file:
                for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
                    checksum.update(chunk)
            if checksum.hexdigest() != source["source_sha1"]:
                pending.unlink()
                raise ValueError(
                    f"Wikimedia source differs from the frozen revision: {filename}"
                )
            pending.rename(cached)
        source["local"] = cached

    requests = []
    for case in fixtures["clips"]:
        name = f"position_{case['position']:02d}"
        folder = output / "inputs" / name
        folder.mkdir(parents=True, exist_ok=True)
        video = folder / "driver.mp4"
        image = folder / "first_frame.png"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{case['start_seconds']:.3f}",
                "-i",
                fixtures["sources"][case["source"]]["local"],
                "-t",
                "1.000",
                "-vf",
                RESIZE,
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "25",
                "-vsync",
                "cfr",
                "-threads",
                "16",
                video,
            ],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", video, "-frames:v", "1", image],
            check=True,
        )
        requests.append(
            {
                "driver": f"/outputs/inputs/{name}/driver.mp4",
                "image": f"/outputs/inputs/{name}/first_frame.png",
                "output": f"/outputs/generated/{name}.mp4",
            }
        )
    (output / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["mofa_video_hybrid"], default="mofa_video_hybrid"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/mofa_video_hybrid"
    )
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--prepare", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
        return
    output = args.output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                RUN,
                "--mofa-hybrid",
                "-m",
                "evaluation.mofa_landmarks.evaluate_MLU590",
                "--prepare",
                "/outputs",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/mofa_video_hybrid/run.sh",
                "--requests",
                "/outputs/requests.json",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            RUN,
            "--mofa-hybrid",
            "-m",
            "evaluation.mofa_landmarks.score_MLU590",
            "--inputs",
            "/outputs/inputs",
            "--generated",
            "/outputs/generated",
            "--output",
            "/outputs/metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
