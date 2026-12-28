import hashlib

import torch

LRM_SHA256 = "ec0edc6eed553910bdf8a1ceb204d8837d7b823826dca55f673c84046078094b"


def load_lrm(path):
    # The original Lightning checkpoint includes pickled OmegaConf objects.
    digest = hashlib.sha256()
    with open(path, "rb") as checkpoint:
        for block in iter(lambda: checkpoint.read(8 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != LRM_SHA256:
            raise ValueError(f"Unexpected CharacterGen checkpoint: {path}")
        checkpoint.seek(0)
        return torch.load(checkpoint, map_location="cpu", weights_only=False)
