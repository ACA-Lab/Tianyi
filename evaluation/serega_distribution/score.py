"""Score Serega's 100 generated images against 13 frozen Commons face crops."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import requests

from evaluation.clean_fid.metrics import prepare_inception, score_folders

MANIFEST = Path(__file__).with_name("references.json")


def rgb_hash(image):
    return hashlib.sha256(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).tobytes()).hexdigest()


def prepare_references(folder, rows):
    folder.mkdir(exist_ok=True)
    with requests.Session() as session:
        session.headers["User-Agent"] = (
            "Tianyi-Evaluation/1.0 (https://github.com/ACA-Lab/Tianyi)"
        )
        for row in rows:
            path = folder / row["filename"]
            if not path.is_file():
                with session.get(row["download"], timeout=60) as response:
                    response.raise_for_status()
                    data = response.content
                if hashlib.sha256(data).hexdigest() != row["source_sha256"]:
                    raise ValueError(f"Commons original changed: {row['page']}")
                original = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                x0, y0, x1, y1 = row["crop_xyxy"]
                image = cv2.resize(
                    original[y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_AREA
                )
                if rgb_hash(image) != row["rgb_sha256"]:
                    raise ValueError(f"Crop pixels changed: {row['page']}")
                cv2.imwrite(str(path), image)
            elif rgb_hash(cv2.imread(str(path))) != row["rgb_sha256"]:
                raise ValueError(f"Reference pixels changed: {path}")


def main():
    output = Path("/outputs")
    generated = output / "generated"
    names = [path.name for path in sorted(generated.glob("*.png"))]
    if names != [f"sample-{index:03d}.png" for index in range(100)]:
        raise ValueError("Expected all 100 Serega samples")
    rows = json.loads(MANIFEST.read_text())
    prepare_inception()
    reference = output / "references"
    prepare_references(reference, rows)
    if sorted(path.name for path in reference.iterdir()) != [
        row["filename"] for row in rows
    ]:
        raise ValueError("The references folder must contain only the 13 frozen crops")
    fid, kid = score_folders(generated, reference, batch_size=16, kid_seed=42)
    result = {"fid": fid, "kid": kid, "generated": len(names), "reference": len(rows)}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
