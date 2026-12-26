"""Score motion direction on AniDoc's published sample4 reference and driver."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from torch.hub import download_url_to_file

DATA = (
    "https://raw.githubusercontent.com/yihao-meng/AniDoc/"
    "77e0696cea9df7bb1cd2c254ba21639d3a6ab8f8/data_test"
)
FIXTURES = {
    "sample4.png": "3e98d13369d7f5cfb06a96576bd821283b6e18cde4f1167090516f5153453c45",
    "sample4.mp4": "525c93ca2f0f2ce520025378903f82bb87c3479c0410914a1ef3ba35dda3b3f3",
}
FRAME_COUNT = 14


def read_frames(path, *, sample=False):
    capture = cv2.VideoCapture(str(path))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        selected = (
            np.linspace(0, count - 1, FRAME_COUNT, dtype=int)
            if sample
            else range(count)
        )
        wanted = set(selected)
        frames = []
        for index in range(count):
            ok, frame = capture.read()
            if not ok:
                break
            if index in wanted:
                frames.append(frame)
    finally:
        capture.release()
    if len(frames) != FRAME_COUNT:
        raise ValueError(
            f"Expected {FRAME_COUNT} selected frames in {path}, got {len(frames)}"
        )
    return [int(index) for index in selected], frames


def optical_flow(frames, size):
    gray = [
        cv2.cvtColor(
            cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
        )
        for frame in frames
    ]
    for first, second in zip(gray, gray[1:]):
        yield cv2.calcOpticalFlowFarneback(
            first, second, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )


def score(control, generated):
    indices, reference = read_frames(control, sample=True)
    _, output = read_frames(generated)
    height, width = output[0].shape[:2]
    size = (width, height)
    transitions = []
    for i, (expected, actual) in enumerate(
        zip(optical_flow(reference, size), optical_flow(output, size))
    ):
        expected_norm = np.linalg.norm(expected, axis=2)
        actual_norm = np.linalg.norm(actual, axis=2)
        active = (expected_norm >= 0.5) & (actual_norm >= 0.5)
        cosine = ratio = None
        if active.any():
            dot = (expected * actual).sum(axis=2)
            cosine = float(
                (
                    dot[active] / (expected_norm[active] * actual_norm[active] + 1e-12)
                ).mean()
            )
            ratio = float((actual_norm[active] / expected_norm[active]).mean())
        transitions.append(
            {
                "transition": i,
                "control_frame_indices": indices[i : i + 2],
                "valid_pixel_fraction": float(active.mean()),
                "direction_cosine": cosine,
                "magnitude_ratio": ratio,
            }
        )
    valid = [row for row in transitions if row["direction_cosine"] is not None]
    return {
        "metric": "anidoc_author_pair_motion_direction_cosine_macro_valid_transitions",
        "precision_value": float(np.mean([row["direction_cosine"] for row in valid]))
        if valid
        else None,
        "compared_transitions": len(valid),
        "per_transition": transitions,
    }


def main(inference_module="tianyi.models.anidoc.infer"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    for name, sha256 in FIXTURES.items():
        path = work / name
        if not path.is_file():
            download_url_to_file(f"{DATA}/{name}", str(path), sha256)
    control = work / "sample4.mp4"
    if not args.score_only:
        subprocess.run(
            [
                sys.executable,
                "-m",
                inference_module,
                "--reference",
                str(work / "sample4.png"),
                "--control",
                str(control),
                "--output-dir",
                str(work),
                "--seed",
                "42",
            ],
            check=True,
        )
    metrics = score(control, work / "sample4_sample4.mp4")
    (work / "motion_direction.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["precision_value"])


if __name__ == "__main__":
    main()
