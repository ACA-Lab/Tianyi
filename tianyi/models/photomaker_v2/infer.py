"""Generate identity-conditioned images with PhotoMaker V2."""

import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from photomaker import FaceAnalysis2, analyze_faces
from PIL import Image

from tianyi.models.image_to_image import read_requests
from tianyi.models.insightface_models import extract_pack
from tianyi.models.photomaker_sdxl import load_pipeline


@lru_cache(maxsize=1)
def read_identity(detector, path):
    with Image.open(path) as source:
        reference = source.convert("RGB")
    faces = analyze_faces(detector, np.asarray(reference)[:, :, ::-1])
    if not faces:
        raise ValueError(f"No face detected in {path}")
    embedding = torch.from_numpy(np.asarray(faces[0]["embedding"])).float()
    return reference, embedding.unsqueeze(0)


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.set_num_threads(4)
    with TemporaryDirectory(prefix="photomaker-") as directory:
        extract_pack(Path(directory), "buffalo_l")
        detector = FaceAnalysis2(
            name="buffalo_l",
            root=directory,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            allowed_modules=["detection", "recognition"],
        )
        detector.prepare(ctx_id=0, det_size=(640, 640))
        pipe = load_pipeline(config["adapter"], "v2")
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
