"""Score agreement between the frozen NormalBae surface normal estimates."""

from types import SimpleNamespace

import numpy as np
import torch
from controlnet_aux.normalbae import NormalBaeDetector
from controlnet_aux.normalbae.nets.NNET import NNET
from controlnet_aux.normalbae.utils.utils import load_checkpoint
from huggingface_hub import hf_hub_download
from PIL import Image

REPOSITORY = "lllyasviel/Annotators"
REVISION = "982e7edaec38759d914a963c48c4726685de7d96"


def vectors(image):
    raw = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    lengths = np.linalg.norm(raw, axis=2, keepdims=True)
    return raw / np.maximum(lengths, 1e-8), lengths[..., 0]


def normal_agreement(source, output):
    a, a_length = vectors(source)
    b, b_length = vectors(output)
    valid = (a_length > 0.1) & (b_length > 0.1)
    count = int(valid.sum())
    if count < 100:
        raise ValueError("Fewer than 100 valid normal vectors in this image")
    return {
        "score": float(np.sum(a[valid] * b[valid], axis=1).mean()),
        "valid_pixels": count,
    }


class NormalBae:
    def __init__(self):
        torch.set_num_threads(4)
        checkpoint = hf_hub_download(REPOSITORY, "scannet.pt", revision=REVISION)
        # The 0.0.3 factory hard-codes an unfrozen Hub download. Build the same
        # network with its published arguments, then load the archived checkpoint.
        options = SimpleNamespace(
            mode="client",
            architecture="BN",
            pretrained="scannet",
            sampling_ratio=0.4,
            importance_ratio=0.7,
        )
        self.detector = NormalBaeDetector(load_checkpoint(checkpoint, NNET(options)))
        self.detector.model.cpu().eval()

    def predict(self, image):
        return self.detector(
            image, detect_resolution=512, image_resolution=512, return_pil=True
        )

    def make_condition(self, image, _seed):
        return self.predict(image).resize((512, 512), Image.Resampling.LANCZOS)

    def score(self, condition, generated):
        return normal_agreement(condition, self.predict(generated))
