"""Measure face detection coverage and reference identity on the 100 generated images."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from tianyi.models.insightface_models import extract_pack


def embedding(detector, path, native_normalization):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not decode {path}")
    faces = detector.get(image)
    if not faces:
        return None
    face = max(faces, key=lambda item: np.prod(item.bbox[2:] - item.bbox[:2]))
    if native_normalization:
        values = np.asarray(face.normed_embedding, dtype=np.float64)
        return values if np.isfinite(values).all() else None
    values = np.asarray(face.embedding, dtype=np.float64)
    norm = np.linalg.norm(values)
    return values / norm if norm and np.isfinite(values).all() else None


def cosines(output, pack, *, native_normalization=False):
    native_normalization = native_normalization or pack == "buffalo_l"
    with TemporaryDirectory(prefix="identity-score-") as directory:
        extract_pack(Path(directory), pack)
        detector = FaceAnalysis(
            name=pack,
            root=directory,
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition"],
        )
        detector.prepare(ctx_id=-1, det_size=(640, 640))
        reference = embedding(detector, output / "reference.png", native_normalization)
        if reference is None:
            raise ValueError("The reference image has no detectable face")
        scores = []
        for index in range(100):
            candidate = embedding(
                detector, output / "images" / f"{index:03d}.png", native_normalization
            )
            scores.append(
                None
                if candidate is None
                else float(
                    np.dot(reference, candidate)
                    / (np.linalg.norm(reference) * np.linalg.norm(candidate) + 1e-12)
                )
            )
        return scores


def summarize(scores, bootstrap_seed=2042):
    found = [value for value in scores if value is not None]
    values = np.array([0.0 if value is None else value for value in scores])
    random = np.random.default_rng(bootstrap_seed)
    bootstrap = values[random.integers(0, len(values), size=(2000, len(values)))].mean(
        axis=1
    )
    return {
        "sample_count": len(values),
        "face_detected_count": len(found),
        "face_detection_coverage": len(found) / len(values),
        "coverage_adjusted_face_identity_cosine": float(values.mean()),
        "bootstrap_95pct_percentile_ci": np.quantile(
            bootstrap, [0.025, 0.975]
        ).tolist(),
        "mean_face_identity_cosine_when_detected": float(np.mean(found))
        if found
        else None,
        "per_sample_cosine": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", choices=("buffalo_l", "antelopev2"))
    parser.add_argument("--bootstrap-seed", type=int, default=2042)
    parser.add_argument("--native-normalization", action="store_true")
    args = parser.parse_args()
    output = Path("/outputs")
    scores = cosines(output, args.pack, native_normalization=args.native_normalization)
    result = summarize(scores, args.bootstrap_seed)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "per_sample_cosine"}
        )
    )
