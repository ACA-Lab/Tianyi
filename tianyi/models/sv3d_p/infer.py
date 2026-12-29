"""Generate an orbital video from a segmented RGBA image and a camera path."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from PIL import Image

from scripts.sampling.simple_video_sample import sample

AUTHOR_ROOT = Path("/opt/tianyi/sv3d")


def generate(requests, *, device="cuda"):
    checkpoint = hf_hub_download(
        "stabilityai/sv3d",
        "sv3d_p.safetensors",
        revision="31213729b4314a44b574ce7cc2d0c28356f097ed",
    )
    os.chdir(AUTHOR_ROOT)
    for request in requests:
        image = request["image"]
        with Image.open(image) as source:
            if source.mode != "RGBA":
                raise ValueError(f"{image} must have an alpha channel.")
        camera = request["camera"]
        azimuths = camera["azimuths_deg"]
        elevations = camera["elevations_deg"]
        if len(azimuths) != 21 or len(elevations) != 21:
            raise ValueError(
                "SV3D_p requires 21 azimuths and 21 elevations in degrees."
            )
        output_dir = request["output_dir"]
        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_dir) as directory:
            sample(
                input_path=str(image),
                checkpoint=checkpoint,
                version="sv3d_p",
                num_steps=20,
                seed=request["seed"],
                decoding_t=1,
                output_folder=directory,
                device=device,
                azimuths_deg=azimuths,
                elevations_deg=elevations,
            )
            (Path(directory) / "000000.mp4").replace(output_dir / "generated.mp4")


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requests",
        type=Path,
        help="JSON array of image, camera, seed and output_dir requests",
    )
    parser.add_argument("--image", type=Path)
    parser.add_argument(
        "--camera", type=Path, help="JSON containing azimuths_deg and elevations_deg"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.requests:
        requests = json.loads(args.requests.read_text())
    else:
        if not (args.image and args.camera and args.output_dir):
            parser.error("Provide --requests or --image, --camera and --output-dir.")
        requests = [
            {
                "image": args.image,
                "camera": json.loads(args.camera.read_text()),
                "seed": args.seed,
                "output_dir": args.output_dir,
            }
        ]
    for request in requests:
        request["image"] = Path(request["image"]).resolve()
        request["output_dir"] = Path(request["output_dir"]).resolve()
    generate(requests, device=device)


if __name__ == "__main__":
    main()
