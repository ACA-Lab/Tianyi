"""Generate portraits with IP-Adapter FaceID on MLU590."""

from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.insightface_models import extract_pack
from tianyi.models.ip_adapter_faceid.infer import load_adapter
from tianyi.platforms.MLU_590.photomaker_v2.face_port import FacePort
from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = "mlu:0"
CONFIG = Path(__file__).resolve().parents[3] / "models/ip_adapter_faceid/config.json"


def load_pipeline(config, *, face_root):
    torch.set_num_threads(4)
    set_precision()
    extract_pack(face_root, "buffalo_l")
    detector = FacePort(face_root / "models/buffalo_l", DEVICE)
    return load_adapter(config, device=DEVICE), detector


@lru_cache(maxsize=1)
def read_identity(detector, path):
    with Image.open(path) as source:
        image = np.asarray(source.convert("RGB"))[:, :, ::-1].copy()

    # The A100 conditioning used the ONNX Runtime CUDA provider with TF32.
    torch.set_float32_matmul_precision("high")
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = True
    try:
        faces = detector.get(image, det_size=(640, 640))
    finally:
        set_precision()
    if len(faces) != 1:
        raise ValueError(f"Expected one face in {path}, found {len(faces)}")
    return torch.from_numpy(faces[0]["normed_embedding"]).unsqueeze(0)


@torch.inference_mode()
def generate(runtime, request, sampling):
    adapter, detector = runtime
    image = adapter.generate(
        faceid_embeds=read_identity(detector, request["image"]),
        prompt=request["prompt"],
        seed=request["seed"],
        **sampling,
    )[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="ip-adapter-faceid-") as directory:
        run_cli(
            partial(load_pipeline, face_root=Path(directory)), generate, CONFIG, __doc__
        )
