"""Score the fixed face crop for the authors' 148-frame LivePortrait example."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

FIXTURE_URL = "https://raw.githubusercontent.com/KlingAIResearch/LivePortrait/9b294b3d0536135442ea73cb01e6cb3ca7029dd3/assets/examples"
FIXTURE = {
    "source/s9.jpg": "84a6bfcb3346951cef85c0b0bb07856794e0b04d5b65322c18d77198fbf43f2a",
    "driving/d5.pkl": "91f2863838a089fe418b22864e7c48ac1f2b9d4513afb033a9d9dd5979a90b8c",
}
DETECTOR = "insightface/models/buffalo_l/det_10g.onnx"


def prepare(work_dir):
    work_dir.mkdir(parents=True, exist_ok=True)
    for name, digest in FIXTURE.items():
        path = work_dir / Path(name).name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(f"{FIXTURE_URL}/{name}", timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Incorrect fixture hash for {name}")
        path.write_bytes(data)


def face_crop(source, detector_root):
    from insightface.app import FaceAnalysis

    detector = FaceAnalysis(
        name="buffalo_l",
        root=str(detector_root),
        allowed_modules=["detection"],
        providers=["CPUExecutionProvider"],
    )
    detector.prepare(ctx_id=-1, det_size=(640, 640))
    faces = detector.get(source)
    if not faces:
        raise ValueError("No face detected in s9.jpg.")
    box = max(
        faces,
        key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]),
    ).bbox
    left, top, right, bottom = (int(round(value)) for value in box)
    height, width = source.shape[:2]
    return max(0, left), max(0, top), min(width, right), min(height, bottom)


def grayscale_crop(bgr, box):
    import cv2

    left, top, right, bottom = box
    grayscale = cv2.cvtColor(bgr[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    return cv2.resize(grayscale, (256, 256), interpolation=cv2.INTER_AREA)


def score(work_dir, detector_root):
    import cv2
    import numpy as np
    from skimage.metrics import structural_similarity

    source = cv2.imread(str(work_dir / "s9.jpg"))
    box = face_crop(source, detector_root)
    reference = grayscale_crop(source, box)
    video = cv2.VideoCapture(str(work_dir / "s9--d5.mp4"))
    try:
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if count != 148:
            raise ValueError(f"Expected 148 frames, found {count}.")
        values = []
        for index in np.linspace(0, count - 1, 15, dtype=int).tolist():
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = video.read()
            if not ok or frame.shape[:2] != source.shape[:2]:
                raise ValueError(f"Frame {index} must decode at the source resolution.")
            similarity = structural_similarity(
                reference, grayscale_crop(frame, box), data_range=255
            )
            values.append({"frame_index": index, "ssim": float(similarity)})
    finally:
        video.release()
    return {
        "metric": "source_face_crop_gray_ssim_mean_15frames_singlepair_noGT_proxy",
        "value": sum(row["ssim"] for row in values) / len(values),
        "bbox_xyxy": box,
        "per_frame": values,
    }


def run_example(runner, scorer, output_dir, description, *, score_env):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, default=output_dir)
    args = parser.parse_args()
    prepare(args.output_dir)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            runner,
            "--source",
            "/outputs/s9.jpg",
            "--driving",
            "/outputs/d5.pkl",
            "--seed",
            "42",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            *scorer,
            "-m",
            "evaluation.liveportrait.evaluate",
            "score",
            "--work-dir",
            "/outputs",
        ],
        env={**env, **score_env},
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.work_dir)
    else:
        from huggingface_hub import snapshot_download

        weights = Path(
            snapshot_download(
                "KlingTeam/LivePortrait",
                revision="82a4fa6735ca58432b6ce39301b4b9ee066dea47",
                allow_patterns=[DETECTOR],
            )
        )
        result = json.dumps(
            score(args.work_dir, weights / "insightface"), indent=2, allow_nan=False
        )
        (args.work_dir / "metrics.json").write_text(result + "\n")
        print(result)


if __name__ == "__main__":
    main()
