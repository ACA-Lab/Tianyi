"""Score identity cosine with FacexLib IR-SE50 and the frozen SCRFD settings."""

import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from facexlib.recognition.arcface_arch import Backbone
from filelock import FileLock
from insightface.utils.face_align import norm_crop
from torch.hub import download_url_to_file, get_dir

from tianyi.models.arc2face.face_analysis import largest_face, load_detector

WEIGHT = "recognition_arcface_ir_se50.pth"
WEIGHT_URL = f"https://github.com/xinntao/facexlib/releases/download/v0.1.0/{WEIGHT}"
WEIGHT_SHA256 = "a035c768259b98ab1ce0e646312f48b9e1e218197a0f80ac6765e88f8b6ddf28"


def load_scorer():
    path = Path(get_dir()) / "checkpoints" / WEIGHT
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if not path.is_file():
            download_url_to_file(WEIGHT_URL, str(path), hash_prefix=WEIGHT_SHA256)
    model = Backbone(num_layers=50, drop_ratio=0.6, mode="ir_se").cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def feature(model, image, faces):
    aligned = norm_crop(image, landmark=largest_face(faces).kps, image_size=112)
    tensor = torch.from_numpy(aligned.astype(np.float32)).permute(2, 0, 1)[None]
    return F.normalize(model(((tensor - 127.5) / 127.5).cuda()), dim=1)


@torch.inference_mode()
def score_pair(model, detector, request):
    generated_path = Path(request["output"])
    if not generated_path.is_file():
        return {"status": "generation_failed", "identity_cosine": 0.0}
    reference = cv2.imread(request["image"])
    output = cv2.imread(str(generated_path))
    reference_faces = detector.get(reference)
    output_faces = detector.get(output) if output is not None else []
    counts = {
        "input_detection_count": len(reference_faces),
        "generated_detection_count": len(output_faces),
    }
    if not reference_faces or not output_faces:
        return {**counts, "status": "face_detection_failure", "identity_cosine": 0.0}
    ref = feature(model, reference, reference_faces)
    gen = feature(model, output, output_faces)
    return {**counts, "status": "scored", "identity_cosine": float((ref * gen).sum())}


def main():
    root = Path("/outputs")
    requests = [
        json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines()
    ]
    model = load_scorer()
    with TemporaryDirectory(prefix="arc2face-score-") as directory:
        detector = load_detector(Path(directory))
        rows = [
            {**request, **score_pair(model, detector, request)} for request in requests
        ]
    detected = [row["identity_cosine"] for row in rows if row["status"] == "scored"]
    summary = {
        "mean_identity_cosine_all_48": mean(row["identity_cosine"] for row in rows),
        "n_reference": len(rows),
        "n_scored": len(detected),
        "n_generation_failed": sum(
            row["status"] == "generation_failed" for row in rows
        ),
        "mean_identity_cosine_detected_only_secondary": mean(detected)
        if detected
        else None,
        "per_sample": rows,
    }
    (root / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
