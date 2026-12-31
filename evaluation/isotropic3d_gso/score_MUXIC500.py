"""Score the C500 GSO turntable with the archived FFmpeg and CPU Inception-v3 setup."""

import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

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
    count = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            video,
        ],
        text=True,
    ).strip()
    if count != "120":
        raise ValueError(f"Expected 120 frames in {video}, got {count}")

    select = "+".join(f"eq(n\\,{index})" for index in FRAME_INDICES)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                video,
                "-vf",
                f"select={select}",
                "-vsync",
                "0",
                folder / "frame_%02d.png",
            ],
            check=True,
        )
        paths = sorted(folder.glob("frame_*.png"))
        if len(paths) != len(FRAME_INDICES):
            raise ValueError(f"Expected {len(FRAME_INDICES)} PNGs, got {len(paths)}")
        frames = []
        for path in paths:
            with Image.open(path) as image:
                frames.append(image.convert("RGB"))
        return frames


def load_inception():
    # The offline C500 bundle stages the original checkpoint in the Torch Hub cache.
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
