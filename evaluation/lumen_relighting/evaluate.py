"""Prepare and score the Lumen relighting example."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

AUTHOR_MEDIA = "https://raw.githubusercontent.com/Kunbyte-AI/Lumen/e0334509001d99f8e1ebdf7743640c1627e45c7e/test/pachong_test"
FIXTURE = {
    "source.mp4": (
        "video/single_70/1217498.mp4",
        "a35514f71bc2806f1862a02d8618c52f79eae9891497b835106650aed33818e6",
    ),
    "mask.mp4": (
        "video_rmbg_msk/single_70/1217498.mp4",
        "778980ce675cf5b100b6b9de67dc1cf6f2f18ca70fc3610b4f4ab392af8d306b",
    ),
}
WIDTH, HEIGHT, FRAME_COUNT = 832, 480, 49


def prepare(work_dir):
    work_dir.mkdir(parents=True, exist_ok=True)
    for name, (origin, digest) in FIXTURE.items():
        path = work_dir / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(f"{AUTHOR_MEDIA}/{origin}", timeout=60) as response:
            contents = response.read()
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError(f"Unexpected contents for {origin}.")
        path.write_bytes(contents)


def read_video(path, size=None):
    import cv2

    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return frames
            if size is not None and frame.shape[1::-1] != size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            frames.append(frame)
    finally:
        capture.release()


def score(work_dir):
    import cv2
    import numpy as np

    sources = read_video(work_dir / "source.mp4", (WIDTH, HEIGHT))
    masks = read_video(work_dir / "mask.mp4", (WIDTH, HEIGHT))
    generated = read_video(work_dir / "generated.mp4")
    if not sources or len(sources) != len(masks) or len(generated) != FRAME_COUNT:
        raise ValueError(
            f"Expected equal source/mask lengths and {FRAME_COUNT} output frames."
        )
    rows = []
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    indices = np.linspace(0, len(sources) - 1, FRAME_COUNT, dtype=int).tolist()
    for frame, (source_index, pair) in enumerate(zip(indices, generated, strict=True)):
        if pair.shape[:2] != (HEIGHT, WIDTH * 2):
            raise ValueError(f"Frame {frame} has an unexpected side-by-side size.")
        mask = cv2.cvtColor(masks[source_index], cv2.COLOR_BGR2GRAY) >= 127
        pixels = int(mask.sum())
        if not pixels:
            raise ValueError(
                f"Source frame {source_index} has an empty foreground mask."
            )
        source = cv2.cvtColor(sources[source_index], cv2.COLOR_BGR2GRAY).astype(
            np.float64
        )[mask]
        output = cv2.cvtColor(pair[:, WIDTH:], cv2.COLOR_BGR2GRAY).astype(np.float64)[
            mask
        ]
        a, b = float(source.mean()), float(output.mean())
        va, vb = float(source.var()), float(output.var())
        cov = float(np.mean((source - a) * (output - b)))
        ssim = ((2 * a * b + c1) * (2 * cov + c2)) / (
            (a * a + b * b + c1) * (va + vb + c2)
        )
        rows.append(
            {
                "frame": frame,
                "source_frame_index": source_index,
                "mask_pixels": pixels,
                "mask_coverage": pixels / (WIDTH * HEIGHT),
                "foreground_mean_luma_source_0_255": a,
                "foreground_mean_luma_generated_0_255": b,
                "foreground_luma_delta_generated_minus_source": b - a,
                "foreground_global_ssim_source_vs_generated": ssim,
            }
        )
    return {
        "mean_foreground_global_ssim": float(
            np.mean([r["foreground_global_ssim_source_vs_generated"] for r in rows])
        ),
        "mean_foreground_luma_source_0_255": float(
            np.mean([r["foreground_mean_luma_source_0_255"] for r in rows])
        ),
        "mean_foreground_luma_generated_0_255": float(
            np.mean([r["foreground_mean_luma_generated_0_255"] for r in rows])
        ),
        "mean_foreground_luma_delta_generated_minus_source": float(
            np.mean([r["foreground_luma_delta_generated_minus_source"] for r in rows])
        ),
        "frame_results": rows,
    }


def run_example(runner, scorer, output_dir, description, *, score_env=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=output_dir,
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                runner,
                "--video",
                "/outputs/source.mp4",
                "--mask",
                "/outputs/mask.mp4",
                "--prompt",
                "一个人, 在室内, 卧室, 白天, 阳光从窗户照射进来, 洒在屋子里的床上",
                "--seed",
                "42",
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )
    if score_env:
        env.update(score_env)
    subprocess.run(
        [
            *scorer,
            "-m",
            "evaluation.lumen_relighting.evaluate",
            "score",
            "--work-dir",
            "/outputs",
        ],
        check=True,
        env=env,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.work_dir)
    else:
        metrics = json.dumps(score(args.work_dir), indent=2, allow_nan=False)
        (args.work_dir / "metrics.json").write_text(metrics + "\n")
        print(metrics)


if __name__ == "__main__":
    main()
