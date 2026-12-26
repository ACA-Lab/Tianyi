"""Download checkpoints from the pinned MotionStreamer release."""

import hashlib

import torch
from huggingface_hub import hf_hub_download

REPO = "lxxiao/MotionStreamer"
REVISION = "24631098fe096ab55c4d95a3af410397bb05109a"
CHECKPOINTS = {
    "Causal_TAE/net_last.pth": "8becaeebbd0588d7080ea3baf19ca036fe06851035c8b5f214dac1a5cf23949c",
    "Experiments/t2m_model/latest.pth": "07cd1dd03f703ca7aaa2b817052903bd3b666a4d87806103108c9bef1b4503aa",
    "Evaluator_272/epoch=99.ckpt": "f45b844034e7942ab2c32f52449a4c08e0511ce33694602f70b93a4862a4f51f",
}


def load_weights(name, field):
    path = hf_hub_download(REPO, name, revision=REVISION)
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != CHECKPOINTS[name]:
            raise ValueError(f"Unexpected MotionStreamer checkpoint contents: {name}")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=False)[field]
