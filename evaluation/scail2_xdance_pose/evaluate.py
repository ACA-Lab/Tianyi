"""Measure DWPose PCK@0.20 on 15 SCAIL-2 X-Dance pairs."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

from evaluation.scail2_xdance_pose._dataset import FRAME_COUNT, prepare

CODE = "3dca5db79d9f9ffdd378753ddf6ec66535aace88"
WEIGHTS = "f7c16a3d45ad3783db41471848c80fbc281cabac"


def load_detector(work):
    source = f"https://raw.githubusercontent.com/IDEA-Research/DWPose/{CODE}/ControlNet-v1-1-nightly/annotator/dwpose"
    package = work / "dwpose"
    package.mkdir()
    for name in ("wholebody.py", "onnxdet.py", "onnxpose.py"):
        urlretrieve(f"{source}/{name}", package / name)
    weights = work / "annotator/ckpts"
    weights.mkdir(parents=True)
    for name in ("yolox_l.onnx", "dw-ll_ucoco_384.onnx"):
        (weights / name).symlink_to(
            hf_hub_download("yzd-v/DWPose", name, revision=WEIGHTS)
        )
    sys.path.insert(0, str(work))
    from dwpose.wholebody import Wholebody

    original_dir = Path.cwd()
    os.chdir(work)
    try:
        detector = Wholebody()
    finally:
        os.chdir(original_dir)
    for session in (detector.session_det, detector.session_pose):
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("DWPose scoring requires the CUDA ONNX Runtime provider")
    return detector


def select_person(detector, frame):
    points, confidence = detector(frame)
    if points is None or not len(points):
        return None
    people = []
    for xy, scores in zip(points[:, :18], confidence[:, :18], strict=True):
        xy = xy.astype(np.float32)
        scores = scores.astype(np.float32)
        valid = np.isfinite(xy).all(axis=1) & (scores >= 0.30)
        if np.count_nonzero(valid) >= 8:
            extent = np.maximum(np.ptp(xy[valid], axis=0), 1.0)
            area = float(extent[0] * extent[1])
            people.append((area, float(scores[valid].mean()), xy, valid))
    return max(people, key=lambda row: row[:2]) if people else None


def decoded_frames(video):
    capture = cv2.VideoCapture(str(video))
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return frames
            frames.append(frame)
    finally:
        capture.release()


def score_case(detector, request):
    source = sorted((Path(request["sample_dir"]) / "driving").glob("frame_*.png"))
    videos = decoded_frames(request["output"])
    if len(source) != FRAME_COUNT or len(videos) != FRAME_COUNT:
        raise ValueError(
            f"Expected {FRAME_COUNT} aligned frames for {request['output']}"
        )
    errors = []
    source_detected = 0
    generated_detected = 0
    for path, frame in zip(source, videos, strict=True):
        reference = select_person(detector, cv2.imread(str(path), cv2.IMREAD_COLOR))
        generated = select_person(detector, frame)
        source_detected += reference is not None
        generated_detected += generated is not None
        if reference is None or generated is None:
            continue
        area, _, source_xy, source_valid = reference
        _, _, generated_xy, generated_valid = generated
        common = source_valid & generated_valid
        if common.sum() >= 8:
            delta = generated_xy[common] - source_xy[common]
            errors.extend((np.linalg.norm(delta, axis=1) / np.sqrt(area)).tolist())
    return {
        "case_id": Path(request["output"]).stem,
        "seed": request["seed"],
        "source_detection_coverage": source_detected / FRAME_COUNT,
        "generated_detection_coverage": generated_detected / FRAME_COUNT,
        "valid_joints": len(errors),
        "pck_0.20_body_scale": float(np.mean(np.asarray(errors) <= 0.20))
        if errors
        else None,
        "normalized_mpjpe_body_scale": float(np.mean(errors)) if errors else None,
    }


def score(output):
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    if len(requests) != 15:
        raise ValueError(f"Expected 15 X-Dance pairs, found {len(requests)}")
    with TemporaryDirectory(prefix="scail2-dwpose-") as directory:
        detector = load_detector(Path(directory))
        cases = [score_case(detector, request) for request in requests]

    def mean(metric):
        values = [case[metric] for case in cases if case[metric] is not None]
        return float(np.mean(values)) if values else None

    result = {
        "sample_count": len(cases),
        "macro_mean_pck_0.20_body_scale": mean("pck_0.20_body_scale"),
        "macro_mean_normalized_mpjpe_body_scale": mean("normalized_mpjpe_body_scale"),
        "source_detection_coverage": mean("source_detection_coverage"),
        "generated_detection_coverage": mean("generated_detection_coverage"),
        "cases": cases,
    }
    (output / "dwp_pose_adherence.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.prepare_only:
        prepare(output)
    else:
        score(output)


if __name__ == "__main__":
    main()
