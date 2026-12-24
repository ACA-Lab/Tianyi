"""Compute the unpaired KID on two Neu3D references and three decoded video frames."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import torch
from torchvision.models import inception_v3
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

from evaluation.dimensionx_neu3d.evaluate import PROTOCOL
from evaluation.inception_kid import features, kid


def score(root):
    config = json.loads(PROTOCOL.read_text())
    indices = config["frame_indices"]
    selection = "+".join(f"eq(n,{index})" for index in indices)
    transform = Compose(
        [
            Resize(299),
            CenterCrop(299),
            ToTensor(),
            Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    state = torch.hub.load_state_dict_from_url(
        "https://download.pytorch.org/models/inception_v3_google-1a9a5a14.pth",
        map_location="cpu",
        check_hash=True,
        weights_only=True,
    )
    model = inception_v3(weights=None, init_weights=False)
    model.load_state_dict(state)
    model.fc = torch.nn.Identity()
    model.eval().cuda()
    refs = features(
        model, transform, [root / "inputs" / name for name in config["references"]]
    )
    with TemporaryDirectory(dir=root) as directory:
        frames = Path(directory)
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-y",
                "-i",
                root / "generated.mp4",
                "-vf",
                f"select='{selection}'",
                "-vsync",
                "0",
                "-start_number",
                "0",
                frames / "frame_%04d.png",
            ],
            check=True,
        )
        gens = features(
            model,
            transform,
            [frames / f"frame_{i:04d}.png" for i in range(len(indices))],
        )
    metrics = {
        "kid": kid(refs, gens),
        "n_reference": len(refs),
        "n_generated": len(gens),
        "frame_indices": indices,
    }
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    score(Path("/outputs"))
