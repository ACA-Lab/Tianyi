import json

import numpy as np
import onnxruntime as ort
import torch
from decord import VideoReader, cpu
from PIL import Image
from src.dataset.test_preprocess import align_face, crop_resize_img, process_bbox
from src.dataset.utils import YoloFace

from tianyi.models.hunyuan_portrait.infer import face_checkpoints

METRIC = "arcface_identity_cosine_mean"


def embedding(rgb, detector, session):
    _, _, boxes = detector.detect(rgb[:, :, ::-1])
    if boxes is None or not len(boxes):
        return None
    x, y, w, h = max(boxes, key=lambda box: box[2] * box[3]).astype(np.int32)
    bounds = process_bbox([x, y, x + w, y + h], 1.0, *rgb.shape[:2])
    cropped = np.asarray(
        crop_resize_img(Image.fromarray(rgb), bounds, 512).convert("RGB")
    )
    landmarks, _, boxes = detector.detect(cropped[:, :, ::-1])
    if boxes is None or not len(boxes):
        return None
    index = np.argmax(boxes[:, 2] * boxes[:, 3])
    aligned = align_face(cropped, landmarks[index]).astype(np.float32)
    vector = session.run(None, {"data": aligned.transpose(2, 0, 1)[None]})[0].reshape(
        -1
    )
    norm = np.linalg.norm(vector)
    return vector / norm if np.isfinite(vector).all() and norm > 0 else None


def score_case(image, video, detector, session):
    with Image.open(image) as source:
        expected = embedding(np.asarray(source.convert("RGB")), detector, session)
    reader = VideoReader(str(video), ctx=cpu(0))
    indices = sorted({round(i * (len(reader) - 1) / 14) for i in range(15)})
    frames = []
    for index in indices:
        actual = embedding(reader[index].asnumpy(), detector, session)
        cosine = (
            float(np.dot(expected, actual))
            if expected is not None and actual is not None
            else None
        )
        frames.append({"frame_index": index, "arcface_cosine_to_source": cosine})
    values = [
        row["arcface_cosine_to_source"]
        for row in frames
        if row["arcface_cosine_to_source"] is not None
    ]
    return {
        "video_frame_count": len(reader),
        METRIC: float(np.mean(values)) if values else None,
        "valid_face_rate": len(values) / len(indices),
        "frame_results": frames,
    }


def score(cases):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    detector_path, arcface_path = face_checkpoints()
    detector = YoloFace(pt_path=detector_path, device="cpu")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        arcface_path, sess_options=options, providers=["CPUExecutionProvider"]
    )

    results = []
    for position, (image, directory, seed) in enumerate(cases):
        result = score_case(image, directory / "cropped.mp4", detector, session)
        result.update(position=position, seed=seed)
        (directory / "identity_score.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        results.append(
            {
                key: result[key]
                for key in ("position", "seed", METRIC, "valid_face_rate")
            }
        )

    values = [row[METRIC] for row in results if row[METRIC] is not None]
    return {
        "model_id": "M002021",
        "metric": METRIC,
        "precision_value": float(np.mean(values)) if values else None,
        "sample_count": len(results),
        "valid_samples": len(values),
        "valid_face_rate_mean": float(
            np.mean([row["valid_face_rate"] for row in results])
        ),
        "per_case": results,
    }
