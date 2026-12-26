"""Build the XLabs HED conditions for the 100 GenEval references on A100."""

import hashlib
import json
from pathlib import Path

from huggingface_hub.constants import HF_HOME
from PIL import Image

from evaluation.geneval.coco_references import make_reference


def condition_path(image):
    key = hashlib.sha256(image.tobytes()).hexdigest()
    return (
        Path(HF_HOME)
        / "tianyi/xlabs-hed-v3"
        / f"{image.width}x{image.height}-{key}.png"
    )


def main():
    from tianyi.models.xlabs_flux_controlnet_hed_v3.infer import hed_annotator

    root = Path(__file__).resolve().parents[2]
    config = json.loads(
        (root / "tianyi/models/xlabs_flux_controlnet_hed_v3/config.json").read_text()
    )
    references = Path(__file__).with_name(config["geneval_references"])
    sampling = config["sampling"]
    detect = hed_annotator(config)
    for row in references.read_text().splitlines():
        image = make_reference(json.loads(row)["sources"])
        edges = detect(image, sampling["width"], sampling["height"])
        path = condition_path(image)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(edges).save(path)


if __name__ == "__main__":
    main()
