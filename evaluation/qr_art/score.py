"""Measure exact full-frame QR payload recovery with OpenCV."""

import argparse
import json
from pathlib import Path
from statistics import mean

import cv2
from PIL import Image


def postprocess(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)
    return cv2.copyMakeBorder(
        255 - binary, 48, 48, 48, 48, cv2.BORDER_CONSTANT, value=255
    )


def score(output, *, fixed_postprocess=False):
    detector = cv2.QRCodeDetector()
    rows = []
    for fixture in json.loads((output / "fixtures.json").read_text()):
        path = output / "generated" / fixture["file"]
        with Image.open(path) as image:
            valid = image.mode == "RGB" and image.size == (768, 768)
        bgr = cv2.imread(str(path))
        decoded, points, _ = detector.detectAndDecode(bgr)
        row = {
            **fixture,
            "decoded_payload": decoded,
            "detected": points is not None,
            "valid_output": valid,
            "exact_match": decoded == fixture["payload"],
        }
        if fixed_postprocess:
            processed, _, _ = detector.detectAndDecode(postprocess(bgr))
            row.update(
                processed_payload=processed,
                processed_exact_match=processed == fixture["payload"],
            )
        rows.append(row)
    if fixed_postprocess:
        development, *rows = rows
    result = {
        "sample_count": len(rows),
        "exact_payload_rate": mean(row["exact_match"] for row in rows),
        "decode_rate": mean(bool(row["decoded_payload"]) for row in rows),
        "detection_rate": mean(row["detected"] for row in rows),
        "valid_output_rate": mean(row["valid_output"] for row in rows),
        "samples": rows,
    }
    if fixed_postprocess:
        result["development_sample"] = development
        result["processed_exact_payload_rate"] = mean(
            row["processed_exact_match"] for row in rows
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-postprocess", action="store_true")
    args = parser.parse_args()
    out = Path("/outputs")
    result = score(out, fixed_postprocess=args.fixed_postprocess)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    metric = (
        "processed_exact_payload_rate"
        if args.fixed_postprocess
        else "exact_payload_rate"
    )
    print(result[metric])
