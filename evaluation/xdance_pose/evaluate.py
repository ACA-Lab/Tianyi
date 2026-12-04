"""Reproduce the archived single-case X-Dance pose diagnostic."""

import argparse
import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve

from tianyi.models.wan22_animate.infer import MODEL, POSE_WEIGHTS

DATASET = "https://huggingface.co/datasets/MCG-NJU/X-Dance/resolve/da23eb05841d22367d69505bc8deb42a9e9f181f"
ASSETS = {
    "driver.mp4": (
        "Video-Complex/00005/video.mp4",
        "86a289def802ddc05f34399f5a1b0c7fae1a3e7e4ee6c08dd79839367df4bea7",
    ),
    "reference.png": (
        "Ref-Male-Whole-Body/00003.png",
        "47f0bd1ceb78334081166f9bb0bc919e248d566bb98a8cad51219493e70d1af4",
    ),
}
OUTPUT = Path("/outputs/xdance_pose")
DRIVER_FRAMES = (0, 20, 41, 61)
OUTPUT_FRAMES = (0, 25, 51, 76)


def download(output):
    for name, (asset, digest) in ASSETS.items():
        path = output / name
        if not path.is_file():
            urlretrieve(f"{DATASET}/{asset}", path)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected X-Dance asset: {path}")


def sample_driver(output):
    source = output / "driver.mp4"
    fmt = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=pix_fmt",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(source),
        ],
        text=True,
    ).strip()
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(source),
            "-vf",
            "select='between(n,0,61)',setpts=PTS-STARTPTS",
            "-vsync",
            "0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "0",
            "-pix_fmt",
            fmt,
            str(output / "sample.mp4"),
        ],
        check=True,
    )


def read_frames(path, indices):
    import cv2

    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        for index in range(indices[-1] + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"{path} ended before frame {index}")
            if index in indices:
                frames.append(frame)
    finally:
        capture.release()
    return frames


def normalize_pose(meta):
    import numpy as np

    keypoints = np.asarray(meta["keypoints_body"], dtype=np.float32)
    xy = keypoints[:, :2]
    confidence = keypoints[:, 2]
    valid = (
        np.isfinite(xy).all(axis=1)
        & np.isfinite(confidence)
        & (confidence >= 0.3)
        & (xy >= 0).all(axis=1)
        & (xy <= 1).all(axis=1)
    )
    if valid.sum() < 8:
        return None, valid
    points = xy[valid]
    scale = np.linalg.norm(points.max(axis=0) - points.min(axis=0))
    if scale < 1e-4:
        return None, valid
    return (xy - points.mean(axis=0)) / scale, valid


def score(output):
    import numpy as np
    from huggingface_hub import snapshot_download
    from pose2d import Pose2d

    weights = (
        Path(snapshot_download(**MODEL, allow_patterns=POSE_WEIGHTS))
        / "process_checkpoint"
    )
    detector = Pose2d(
        checkpoint=str(weights / "pose2d/vitpose_h_wholebody.onnx"),
        detector_checkpoint=str(weights / "det/yolov10m.onnx"),
        device="cpu",
    )
    real = read_frames(output / "sample.mp4", DRIVER_FRAMES)
    generated = read_frames(output / "generated.mp4", OUTPUT_FRAMES)
    if any(frame.shape[:2] != (640, 352) for frame in generated):
        raise ValueError("Expected 352 × 640 video for the archived pose ROI")
    scores = []
    joints = []
    for source, prediction in zip(
        detector(real), detector([frame[8:632] for frame in generated])
    ):
        reference, ref_valid = normalize_pose(source)
        candidate, pred_valid = normalize_pose(prediction)
        visible = ref_valid & pred_valid
        if reference is None or candidate is None or visible.sum() < 8:
            continue
        distances = np.linalg.norm(reference[visible] - candidate[visible], axis=1)
        scores.append(((distances <= 0.1).mean(), (distances <= 0.2).mean()))
        joints.extend(distances.tolist())
    if not scores:
        raise ValueError("No sampled frames have eight matching visible joints")
    pck01, pck02 = np.mean(scores, axis=0)
    results = {
        "sample": "M002205-XD-009",
        "source_frames": DRIVER_FRAMES,
        "generated_frames": OUTPUT_FRAMES,
        "compared_frames": len(scores),
        "matched_joints": len(joints),
        "pck_at_0_1": float(pck01),
        "pck_at_0_2": float(pck02),
        "mean_normalized_pose_error": float(np.mean(joints)),
    }
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "sample", "score"), default="all")
    args = parser.parse_args()
    if args.stage == "sample":
        sample_driver(OUTPUT)
        return
    if args.stage == "score":
        score(OUTPUT)
        return

    root = Path(__file__).resolve().parents[2]
    host_output = (
        Path(os.environ.get("TIANYI_OUTPUT_DIR", root / "outputs")) / OUTPUT.name
    )
    host_output.mkdir(parents=True, exist_ok=True)
    download(host_output)
    cpu = [
        "bash",
        str(root / "scripts/run_a100.sh"),
        "a100-cu124-wan22-animate-cpu",
        "python",
        "-m",
        "evaluation.xdance_pose.evaluate",
        "--stage",
    ]
    subprocess.run([*cpu, "sample"], check=True)
    subprocess.run(
        [
            "bash",
            str(root / "tianyi/models/wan22_animate/run.sh"),
            "--image",
            str(OUTPUT / "reference.png"),
            "--driver",
            str(OUTPUT / "sample.mp4"),
            "--output",
            str(OUTPUT / "generated.mp4"),
            "--seed",
            "50",
            "--frames",
            "77",
            "--area",
            "640",
            "360",
            "--padding-rows",
            "8",
        ],
        check=True,
    )
    subprocess.run([*cpu, "score"], check=True)


if __name__ == "__main__":
    main()
