"""Prepare filtered PiDiNet outlines for the 100 matched COCO photos on A100."""

import hashlib
import json
from pathlib import Path

from huggingface_hub.constants import HF_HOME

from evaluation.geneval.coco_references import make_reference
from tianyi.models.mistoline_flux_dev.infer import load_detector, outline


def condition_path(image):
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    return (
        Path(HF_HOME)
        / "tianyi/pidinet-1024"
        / f"{image.width}x{image.height}-{digest}.png"
    )


def main():
    root = Path(__file__).resolve().parents[2]
    config = json.loads(
        (root / "tianyi/models/mistoline_flux_dev/config.json").read_text()
    )
    detector = load_detector(config["edge_detector"])
    refs = Path(__file__).with_name(config["geneval_references"])
    for line in refs.read_text().splitlines():
        image = make_reference(json.loads(line)["sources"])
        path = condition_path(image)
        path.parent.mkdir(parents=True, exist_ok=True)
        outline(detector, image).save(path)


if __name__ == "__main__":
    main()
