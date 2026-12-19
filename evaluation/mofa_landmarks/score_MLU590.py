"""Score MOFA's landmark following on the frozen 15-clip protocol."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tianyi.platforms.MLU_590.mofa_video_hybrid.runtime import setup

FIXTURES = Path(__file__).with_name("fixtures.json")
FRAME_COUNT = 25


def score_clip(extractor, source, driver, output, work):
    target, target_detected = extractor.extract(source, driver, work / "target")
    try:
        predicted, predicted_detected = extractor.extract(
            source, output, work / "predicted"
        )
    except IndexError:
        # A missing face box aborts the whole-video pass in the upstream detector.
        target_detected = extractor.detect_frames(driver)
        predicted, predicted_detected = extractor.extract_partial(
            source, output, work / "partial"
        )
    target, predicted = target[:FRAME_COUNT], predicted[:FRAME_COUNT]
    eye_distance = np.linalg.norm(target[:, 36] - target[:, 45], axis=1)
    valid = (
        target_detected[:FRAME_COUNT]
        & predicted_detected[:FRAME_COUNT]
        & np.isfinite(target).all(axis=(1, 2))
        & np.isfinite(predicted).all(axis=(1, 2))
        & (eye_distance > 1)
    )
    if not valid.any():
        raise ValueError(f"No paired landmark detections for {output}")
    errors = (
        np.linalg.norm(predicted[valid] - target[valid], axis=2).mean(axis=1)
        / eye_distance[valid]
    )
    per_frame_nme = [None] * FRAME_COUNT
    for index, error in zip(np.flatnonzero(valid), errors, strict=True):
        per_frame_nme[index] = float(error)
    return {
        "valid_frames": int(valid.sum()),
        "per_frame_nme": per_frame_nme,
        "mean_nme": float(errors.mean()),
    }


def main():
    setup()
    from tianyi.platforms.MLU_590.mofa_video_hybrid.landmarks import LandmarkExtractor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    clips = json.loads(FIXTURES.read_text())["clips"]
    extractor = LandmarkExtractor()
    rows = []
    with TemporaryDirectory() as directory:
        for clip in clips:
            position = clip["position"]
            name = f"position_{position:02d}"
            result = score_clip(
                extractor,
                args.inputs / name / "first_frame.png",
                args.inputs / name / "driver.mp4",
                args.generated / f"{name}.mp4",
                Path(directory) / name,
            )
            rows.append({"position": position, **result})

    frame_errors = [
        value for row in rows for value in row["per_frame_nme"] if value is not None
    ]
    summary = {
        "macro_nme": float(np.mean([row["mean_nme"] for row in rows])),
        "frame_weighted_nme": float(np.mean(frame_errors)),
        "valid_frames": len(frame_errors),
        "possible_frames": len(rows) * FRAME_COUNT,
        "clips": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
