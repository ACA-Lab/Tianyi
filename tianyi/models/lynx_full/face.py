"""Stage the published detector and ArcFace weights for the Lynx loader."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.facexlib_weights import arcface_weights
from tianyi.models.insightface_models import extract_pack


@contextmanager
def face_models():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        extract_pack(root, "buffalo_l", filenames={"det_10g.onnx"})
        weight = arcface_weights()
        models = root / "facexlib"
        models.mkdir()
        (models / weight.name).symlink_to(weight)
        os.environ["LYNX_FACE_ROOT"] = directory
        yield
