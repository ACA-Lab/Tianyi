"""Score the author pair using 16 evenly spaced ArcFace comparisons."""

import json
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import snapshot_download
from insightface.app import FaceAnalysis
from PIL import Image

from tianyi.platforms.MLU_590.skyreels_a1.infer import FACE_MODELS, REPO, REVISION


def embedding(detector, image):
    faces = detector.get(image)
    if not faces:
        return None
    face = max(faces, key=lambda item: np.prod(item.bbox[2:] - item.bbox[:2]))
    return face.embedding.astype(np.float64)


def main():
    snapshot = Path(
        snapshot_download(
            REPO,
            revision=REVISION,
            allow_patterns=f"{FACE_MODELS}/models/buffalo_l/*.onnx",
        )
    )
    detector = FaceAnalysis(
        name="buffalo_l",
        root=str(snapshot / FACE_MODELS),
        providers=["CPUExecutionProvider"],
    )
    detector.prepare(ctx_id=-1, det_size=(320, 320))
    output = Path("/outputs")
    with Image.open(output / "ref_images/1.png") as image:
        reference = embedding(
            detector, np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        )
    if reference is None:
        raise ValueError("No face in the author reference")

    video = cv2.VideoCapture(str(output / "generated.mp4"))
    results = []
    try:
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if count != 47:
            raise ValueError(f"Expected 47 frames in the evaluated clip, got {count}")
        for index in np.linspace(0, count - 1, 16, dtype=int).tolist():
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            success, frame = video.read()
            if not success:
                raise ValueError(f"Cannot decode frame {index}")
            target = embedding(detector, frame)
            similarity = None
            if target is not None:
                similarity = float(
                    np.dot(reference, target)
                    / (np.linalg.norm(reference) * np.linalg.norm(target))
                )
            results.append({"frame_index": index, "cosine": similarity})
    finally:
        video.release()
    scores = [row["cosine"] for row in results if row["cosine"] is not None]
    if not scores:
        raise ValueError("No generated faces in the sampled frames")
    metrics = {
        "arcface_identity_cosine_mean_1pair_proxy": float(np.mean(scores)),
        "coverage": len(scores) / len(results),
        "per_frame": results,
    }
    (output / "identity_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
