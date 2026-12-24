"""Measure polynomial KID on the two held-out views and three generated frames."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import torch
from PIL import Image
from torchvision.models import inception_v3
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor

from evaluation.dimensionx_neu3d.evaluate_MLU590 import PROTOCOL


def kid(refs, generated):
    def kernel(x, y):
        return (x @ y.T / x.shape[1] + 1) ** 3

    def within(x):
        gram = kernel(x, x)
        return (gram.sum() - gram.trace()) / (len(x) * (len(x) - 1))

    return (
        within(refs) + within(generated) - 2 * kernel(refs, generated).mean()
    ).item()


@torch.inference_mode()
def score(root):
    config = json.loads(PROTOCOL.read_text())
    indices = config["frame_indices"]
    selection = "+".join(f"eq(n,{i})" for i in indices)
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
    model.eval()

    def features(paths):
        rows = []
        for path in paths:
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB"))
            rows.append(model(tensor.unsqueeze(0))[0])
        return torch.stack(rows).double()

    refs = features(root / "inputs" / name for name in config["references"])
    with TemporaryDirectory() as folder:
        frames = Path(folder)
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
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
        generated = features(frames / f"frame_{i:04d}.png" for i in range(len(indices)))

    metrics = {
        "kid": kid(refs, generated),
        "n_reference": len(refs),
        "n_generated": len(generated),
        "frame_indices": indices,
    }
    text = json.dumps(metrics, indent=2) + "\n"
    (root / "metrics.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    torch.set_num_threads(8)
    score(Path("/outputs"))
