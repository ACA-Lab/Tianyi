"""Measure primary-person body-pose adherence in generated DAVIS videos."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import av
import numpy as np

from evaluation.davis_pose.data import estimate, load_detector, prepare_cases

SAMPLES = (0, 8, 16, 24, 32)


def dominant_body(people, size):
    bodies = []
    for person in people:
        raw = person.get("pose_keypoints_2d") or []
        if len(raw) < 54:
            continue
        points = np.asarray(raw[:54], dtype=np.float64).reshape(18, 3)
        xy = points[:, :2] / np.asarray(size)
        valid = (
            (points[:, 2] >= 0.3)
            & np.isfinite(xy).all(axis=1)
            & ((xy >= 0) & (xy <= 1)).all(axis=1)
        )
        if valid.sum() < 6:
            continue
        extent = np.ptp(xy[valid], axis=0)
        diagonal = np.linalg.norm(extent)
        if diagonal > 1e-5:
            bodies.append((float(extent.prod()), xy, valid, diagonal))
    return max(bodies, default=None, key=lambda body: body[0])


def similarity(reference, ref_size, generated, gen_size):
    target = dominant_body(reference["people"], ref_size)
    output = dominant_body(generated["people"], gen_size)
    if target is None or output is None:
        return 0.0, 0
    _, x, visible, scale = target
    _, y, detected, _ = output
    common = visible & detected
    if common.sum() < 6:
        return 0.0, 0
    d = np.linalg.norm(x[common] - y[common], axis=1) / scale
    return float(np.exp(-(d**2) / (2 * 0.1**2)).mean()), int(common.sum())


def score_video(detector, case, output):
    rows = []
    path = case["output"]
    folder = output / "generated_keypoints" / path.stem
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    with av.open(str(path)) as video:
        for index, frame in enumerate(video.decode(video=0)):
            count += 1
            if index not in SAMPLES:
                continue
            _, points = estimate(detector, frame.to_ndarray(format="rgb24"))
            (folder / f"{index:03d}.json").write_text(json.dumps(points))
            target = json.loads((case["keypoints"] / f"{index:03d}.json").read_text())
            score, joints = similarity(
                target, case["source_size"], points, (frame.width, frame.height)
            )
            rows.append({"frame": index, "common_joints": joints, "score": score})
    if count != 33:
        raise ValueError(f"Expected 33 frames in {path}, got {count}")
    return {
        "video": path.name,
        "seed": case["seed"],
        "samples": rows,
        "score": sum(row["score"] for row in rows) / len(rows),
    }


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ltx097_pose_control"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    detector = load_detector()
    cases = prepare_cases(detector, args.output_dir)
    infer.generate(cases)
    rows = [score_video(detector, case, args.output_dir) for case in cases]
    score = sum(row["score"] for row in rows) / len(rows)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(
            {"davis_primary_pose_similarity_proxy": score, "videos": rows}, indent=2
        )
        + "\n"
    )
    print(score)


if __name__ == "__main__":
    main()
