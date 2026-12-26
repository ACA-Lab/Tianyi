"""Prepare the frozen scene and measure unpaired KID on CPU."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import torch
from huggingface_hub import hf_hub_download
from torchvision.models import Inception_V3_Weights, inception_v3

from evaluation.inception_kid import kid
from evaluation.nvcomposer_re10k.evaluate import features, prepare_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    output = Path("/outputs")
    inputs = output / "inputs"
    if args.prepare:
        inputs.mkdir(exist_ok=True)
        prepare_frames(hf_hub_download(**protocol["dataset"]), inputs, protocol)
        return

    references = [inputs / f"{i}.jpg" for i in protocol["reference_indices"]]
    with TemporaryDirectory(dir=output) as directory:
        frames = []
        with av.open(str(output / "generated.mp4")) as video:
            for index, frame in enumerate(video.decode(video=0)):
                path = Path(directory) / f"{index:02d}.png"
                frame.to_image().convert("RGB").save(path)
                frames.append(path)
        if len(frames) != protocol["generated_frames"]:
            raise ValueError(f"Expected 14 NVComposer views, decoded {len(frames)}")

        model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        model.transform_input = False
        model.fc = torch.nn.Identity()
        model.eval()
        value = kid(features(model, references), features(model, frames))

    metrics = {
        "metric": "Single-scene unpaired polynomial KID",
        "value": value,
        "target_count": len(references),
        "generated_count": len(frames),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
