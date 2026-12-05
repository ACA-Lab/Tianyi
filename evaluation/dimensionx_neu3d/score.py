"""Compute the unpaired KID on two Neu3D references and three decoded video frames."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

from evaluation.dimensionx_neu3d.evaluate import PROTOCOL
from evaluation.inception_kid import features, kid, load_model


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
    model = load_model()
    refs = features(
        model, transform, [root / "inputs" / name for name in config["references"]]
    )
    with TemporaryDirectory(dir=root) as directory:
        frames = Path(directory)
        subprocess.run(
            [
                "ffmpeg",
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
