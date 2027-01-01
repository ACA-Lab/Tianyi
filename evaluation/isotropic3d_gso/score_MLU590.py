"""Score the MLU590 GSO turntable with the archived RGB24 and CPU Inception-v3 setup."""

import hashlib
import json
from contextlib import closing
from pathlib import Path

import imageio_ffmpeg
import torch
from PIL import Image
from torchvision.models import inception_v3

from evaluation.isotropic3d_gso.score import (
    FRAME_INDICES,
    features,
    kernel,
    off_diagonal_mean,
)

WEIGHTS_URL = "https://download.pytorch.org/models/inception_v3_google-1a9a5a14.pth"
WEIGHTS_SHA256 = "1a9a5a14f40645a370184bd54f4e8e631351e71399112b43ad0294a79da290c8"


def extract_frames(video):
    frames = []
    with closing(imageio_ffmpeg.read_frames(str(video), pix_fmt="rgb24")) as reader:
        metadata = next(reader)
        size = metadata["size"]
        if size != (512, 512) or abs(metadata["fps"] - 30) > 0.001:
            raise ValueError(f"Unexpected turntable resolution or FPS: {metadata}")
        count = 0
        for count, raw in enumerate(reader, 1):
            if count > 120 or len(raw) != size[0] * size[1] * 3:
                raise ValueError(f"Invalid RGB frame {count} in {video}")
            if count - 1 in FRAME_INDICES:
                frames.append(Image.frombytes("RGB", size, raw))
        if count != 120:
            raise ValueError(f"Expected 120 frames in {video}, got {count}")
    return frames


def load_inception():
    # The offline MLU590 bundle stages the original checkpoint in the Torch Hub cache.
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(WEIGHTS_URL).name
    if not path.is_file():
        raise FileNotFoundError(f"Stage {WEIGHTS_URL} at {path} before scoring")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f"SHA-256 mismatch for {path}, expected {WEIGHTS_SHA256}")
        source.seek(0)
        weights = torch.load(source, map_location="cpu", weights_only=True)

    model = inception_v3(
        weights=None, aux_logits=False, transform_input=False, init_weights=False
    )
    model.load_state_dict(
        {
            key: value
            for key, value in weights.items()
            if not key.startswith("AuxLogits.")
        }
    )
    model.fc = torch.nn.Identity()
    return model.eval().cpu()


def main():
    output = Path("/outputs")
    generated = extract_frames(output / "generated/turntable.mp4")
    reference = []
    for name in ("target_02.png", "target_03.png"):
        with Image.open(output / "fixture" / name) as image:
            reference.append(image.convert("RGB"))

    model = load_inception()
    real = features(model, reference)
    fake = features(model, generated)
    kid = (
        off_diagonal_mean(kernel(real, real))
        + off_diagonal_mean(kernel(fake, fake))
        - 2 * kernel(real, fake).mean()
    )
    result = {
        "kid_proxy": float(kid),
        "generated_count": len(fake),
        "reference_count": len(real),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
