"""Measure exact full-frame QR payload recovery with OpenCV."""

import json
from pathlib import Path
from statistics import mean

import cv2
from PIL import Image


def score(output):
    detector = cv2.QRCodeDetector()
    rows = []
    for fixture in json.loads((output / "fixtures.json").read_text()):
        path = output / "generated" / fixture["file"]
        with Image.open(path) as image:
            valid = image.mode == "RGB" and image.size == (768, 768)
        decoded, points, _ = detector.detectAndDecode(cv2.imread(str(path)))
        rows.append(
            {
                **fixture,
                "decoded_payload": decoded,
                "detected": points is not None,
                "valid_output": valid,
                "exact_match": decoded == fixture["payload"],
            }
        )
    return {
        "sample_count": len(rows),
        "exact_payload_rate": mean(row["exact_match"] for row in rows),
        "decode_rate": mean(bool(row["decoded_payload"]) for row in rows),
        "detection_rate": mean(row["detected"] for row in rows),
        "valid_output_rate": mean(row["valid_output"] for row in rows),
        "samples": rows,
    }


if __name__ == "__main__":
    out = Path("/outputs")
    result = score(out)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["exact_payload_rate"])
