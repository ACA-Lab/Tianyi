"""Generate a portrait from a face, clothing mask and prompt on MLU590."""

import argparse
import json
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision

FACE_FILES = {
    "1k3d68.onnx",
    "2d106det.onnx",
    "det_10g.onnx",
    "genderage.onnx",
    "w600k_r50.onnx",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    args = parser.parse_args()
    requests = [json.loads(line) for line in args.requests.read_text().splitlines()]

    from tianyi.models.storymaker.infer import generate, load_pipeline

    set_precision()
    path = Path(__file__).resolve().parents[3] / "models/storymaker/config.json"
    config = json.loads(path.read_text())
    runtime = load_pipeline(config, device="mlu:0", face_files=FACE_FILES)
    for request in requests:
        generate(runtime, request, config["sampling"], device="mlu:0")


if __name__ == "__main__":
    main()
