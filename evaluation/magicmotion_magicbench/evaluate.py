"""Prepare the MagicBench subset and generate outputs for manual box review."""

import argparse
import hashlib
import json
import os
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("fixtures.json")
ANCHORS = (0, 12, 24, 36, 48)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], check=True)


def extract(archive, name, digest, output):
    content = archive.read(name)
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"MagicBench member differs from the evaluated input: {name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(content)


def prepare(output):
    from huggingface_hub import hf_hub_download

    spec = json.loads(FIXTURES.read_text())
    paths = [
        hf_hub_download(
            "quanhaol/MagicBench", name, repo_type="dataset", revision=spec["revision"]
        )
        for name in ("boxs.zip", "videos.zip")
    ]
    requests = []
    with zipfile.ZipFile(paths[0]) as masks, zipfile.ZipFile(paths[1]) as videos:
        for case in spec["cases"]:
            case_id = case["id"]
            case_dir = output / "conditions" / case_id
            video = case_dir / "source.mp4"
            extract(videos, case["video"], case["video_sha256"], video)
            paths = []
            for name, digest in case["masks"].items():
                frame = output / name
                extract(masks, name, digest, frame)
                paths.append(frame)
            listing = case_dir / "frames.ffconcat"
            listing.write_text(
                "ffconcat version 1.0\n"
                + "".join(f"file '{frame}'\nduration 0.125000000\n" for frame in paths)
                + f"file '{paths[-1]}'\n"
            )
            trajectory = case_dir / "trajectory.mp4"
            ffmpeg(
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                listing,
                "-vsync",
                "cfr",
                "-r",
                "8",
                "-frames:v",
                "49",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "0",
                "-pix_fmt",
                "yuv444p",
                trajectory,
            )
            reference = case_dir / "reference.png"
            ffmpeg(
                "-i",
                video,
                "-vf",
                r"select=eq(n\,0)",
                "-vsync",
                "0",
                "-frames:v",
                "1",
                reference,
            )
            requests.append(
                dict(
                    image=str(reference),
                    trajectory=str(trajectory),
                    prompt=case["prompt"],
                    seed=case["seed"],
                    output=str(output / "videos" / f"{case_id}.mp4"),
                )
            )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


def prepare_review(output):
    from evaluation.zip_members import file_hash

    review = output / "review"
    review.mkdir(exist_ok=True)
    template = {}
    select = "+".join(f"eq(n\\,{index})" for index in ANCHORS)
    for case in json.loads(FIXTURES.read_text())["cases"]:
        case_id = case["id"]
        video = output / "videos" / f"{case_id}.mp4"
        ffmpeg(
            "-i",
            video,
            "-vf",
            f"select='{select}'",
            "-vsync",
            "0",
            review / f"{case_id}-%02d.png",
        )
        template[case_id] = dict(
            video_sha256=file_hash(video),
            frames={str(index): None for index in ANCHORS},
        )
    (review / "boxes_template.json").write_text(json.dumps(template, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/magicmotion_magicbench"
    )
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--prepare-only", action="store_true")
    stage.add_argument("--review-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        prepare(output)
        return
    if args.review_only:
        prepare_review(output)
        return

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    cpu = [
        launcher,
        "a100-cu124-py310-cpu",
        "python",
        "-m",
        "evaluation.magicmotion_magicbench.evaluate",
    ]
    for command in (
        [*cpu, "--prepare-only", "--output-dir", "/outputs"],
        [
            ROOT / "tianyi/models/magicmotion/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        [*cpu, "--review-only", "--output-dir", "/outputs"],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
