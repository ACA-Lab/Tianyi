"""Retrieve the shared FacexLib IR-SE50 checkpoint."""

from pathlib import Path

from filelock import FileLock
from torch.hub import download_url_to_file, get_dir

WEIGHT = "recognition_arcface_ir_se50.pth"
WEIGHT_URL = f"https://github.com/xinntao/facexlib/releases/download/v0.1.0/{WEIGHT}"
WEIGHT_SHA256 = "a035c768259b98ab1ce0e646312f48b9e1e218197a0f80ac6765e88f8b6ddf28"


def arcface_weights():
    path = Path(get_dir()) / "checkpoints" / WEIGHT
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if not path.is_file():
            download_url_to_file(WEIGHT_URL, str(path), hash_prefix=WEIGHT_SHA256)
    return path
