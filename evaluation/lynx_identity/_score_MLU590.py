"""Measure ArcFace similarity on the 15 Lynx clips generated on MLU590."""

import json
from pathlib import Path

import numpy as np
import torch
import torch_mlu  # noqa: F401
from modules.common.face_encoder import FaceEncoderArcFace
from PIL import Image

from evaluation.lynx_identity.score import OUTPUT, embedding, score_video
from tianyi.models.lynx_full.face import face_models
from tianyi.platforms.MLU_590.precision import set_precision


@torch.inference_mode()
def score():
    lines = (OUTPUT / "single.jsonl").read_text().splitlines()
    lines.extend((OUTPUT / "dual.jsonl").read_text().splitlines())
    if len(lines) != 15:
        raise ValueError("Expected 15 Lynx requests")
    torch.mlu.set_device(0)
    set_precision()
    results = []
    with face_models():
        encoder = FaceEncoderArcFace()
        encoder.init_encoder_model("mlu:0")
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
    score()
