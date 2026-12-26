"""Score ArcFace identity on the first, middle, and last frames of each video."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from modules.common.face_encoder import FaceEncoderArcFace, get_landmarks_from_image
from PIL import Image

from tianyi.models.lynx_full.face import face_models

OUTPUT = Path("/outputs")
FRAME_INDICES = (0, 8, 16)


def embedding(encoder, image):
    landmarks = get_landmarks_from_image(image)
    vector = (
        encoder(image, need_proc=True, landmarks=landmarks)
        .squeeze(0)
        .float()
        .cpu()
        .numpy()
    )
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0:
        raise RuntimeError("ArcFace returned an invalid embedding")
    return vector / norm


def score_video(encoder, reference, path):
    video = cv2.VideoCapture(str(path))
    scores = []
    detected = []
    try:
        if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != 17:
            raise ValueError(f"Expected 17 frames in {path}")
        for index in FRAME_INDICES:
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Could not decode frame {index} in {path}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            try:
                vector = embedding(encoder, image)
            except ValueError:
                detected.append(False)
                scores.append(0.0)
            else:
                detected.append(True)
                scores.append(float(np.dot(reference, vector)))
    finally:
        video.release()
    return {
        "video": str(path),
        "frames": FRAME_INDICES,
        "cosines": scores,
        "face_detected": detected,
        "mean": float(np.mean(scores)),
    }


def score(device="cuda"):
    lines = (OUTPUT / "single.jsonl").read_text().splitlines()
    lines.extend((OUTPUT / "dual.jsonl").read_text().splitlines())
    results = []
    with face_models():
        encoder = FaceEncoderArcFace()
        encoder.init_encoder_model(device)
        for line in lines:
            row = json.loads(line)
            with Image.open(row["image"]) as image:
                reference = embedding(encoder, image.convert("RGB"))
            results.append(score_video(encoder, reference, Path(row["output"])))
    report = {
        "arcface_identity_cosine_15x3_missing_face_zero": float(
            np.mean([row["mean"] for row in results])
        ),
        "face_detection_rate": float(
            np.mean([flag for row in results for flag in row["face_detected"]])
        ),
        "samples": results,
    }
    summary = json.dumps(report, indent=2)
    (OUTPUT / "identity_metrics.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    score(parser.parse_args().device)
