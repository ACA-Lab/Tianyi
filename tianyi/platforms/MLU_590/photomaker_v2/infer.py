"""Generate PhotoMaker V2 portraits on MLU590."""

import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from tianyi.models.image_to_image import read_requests
from tianyi.models.insightface_models import extract_pack

from .face_port import FacePort

CONFIG = Path(__file__).resolve().parents[3] / "models/photomaker_v2/config.json"


def set_precision(*, conditioning):
    torch.set_float32_matmul_precision("high" if conditioning else "highest")
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.mlu.matmul.allow_tf32 = conditioning
    torch.backends.mlu.custom.allow_tf32 = conditioning


@lru_cache(maxsize=1)
def read_identity(detector, path):
    with Image.open(path) as source:
        reference = source.convert("RGB")
    # Match the A100 ONNX conditioning precision before returning to FP16 SDXL.
    set_precision(conditioning=True)
    try:
        faces = detector.analyze_faces(np.asarray(reference)[:, :, ::-1].copy())
    finally:
        set_precision(conditioning=False)
    if not faces:
        raise ValueError(f"No face detected in {path}")
    embedding = torch.from_numpy(np.asarray(faces[0]["embedding"])).float()
    return reference, embedding.unsqueeze(0)


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    from tianyi.models.photomaker_sdxl import load_pipeline

    config = json.loads(CONFIG.read_text())
    torch.set_num_threads(4)
    set_precision(conditioning=False)
    with TemporaryDirectory(prefix="photomaker-") as directory:
        extract_pack(Path(directory), "buffalo_l")
        detector = FacePort(Path(directory) / "models/buffalo_l", "mlu:0")
        pipe = load_pipeline(config["adapter"], "v2", device="mlu:0")
        for row in requests:
            reference, embedding = read_identity(detector, Path(row["image"]))
            image = pipe(
                row["prompt"],
                input_id_images=[reference],
                id_embeds=embedding,
                generator=torch.Generator("cpu").manual_seed(row["seed"]),
                **config["sampling"],
            ).images[0]
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            image.convert("RGB").save(output)


if __name__ == "__main__":
    main()
