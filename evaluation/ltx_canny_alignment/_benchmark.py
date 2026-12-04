"""Prepare the frozen walking-video guides and score Canny edge retention."""

import argparse
import json
from itertools import islice
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image
from torch.hub import download_url_to_file

FIXTURE = json.loads(Path(__file__).with_name("fixture.json").read_text())


def edges(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 1), 100, 200) > 0


def prepare(output):
    source = output / "man_walking.mp4"
    if not source.is_file():
        download_url_to_file(
            FIXTURE["video_url"], str(source), hash_prefix=FIXTURE["video_sha256"]
        )
    guides = output / "guides"
    guides.mkdir(parents=True, exist_ok=True)
    size = (FIXTURE["width"], FIXTURE["height"])
    with av.open(str(source)) as clip:
        frames = list(islice(clip.decode(video=0), FIXTURE["frames"]))
    if len(frames) != FIXTURE["frames"]:
        raise ValueError(
            f"Expected {FIXTURE['frames']} source frames, decoded {len(frames)}"
        )
    for index, frame in enumerate(frames):
        rgb = np.asarray(frame.to_image().resize(size, Image.Resampling.LANCZOS))
        image = Image.fromarray(edges(rgb).astype(np.uint8) * 255).convert("RGB")
        image.save(guides / f"guide_{index:03d}.png")


def ratios(matched_generated, matched_guide, generated, guide):
    precision = matched_generated / generated if generated else 0.0
    recall = matched_guide / guide if guide else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def score(video, guides):
    kernel = np.ones((5, 5), dtype=np.uint8)
    records = []
    shape = (FIXTURE["height"], FIXTURE["width"], 3)
    with av.open(str(video)) as clip:
        frame_indices = range(FIXTURE["frames"])
        for index, frame in zip(frame_indices, clip.decode(video=0), strict=True):
            rgb = frame.to_ndarray(format="rgb24")
            if rgb.shape != shape:
                raise ValueError(
                    f"Frame {index} has shape {rgb.shape}, expected {shape}"
                )
            with Image.open(guides / f"guide_{index:03d}.png") as image:
                guide = np.any(np.asarray(image.convert("RGB")) > 0, axis=2)
            generated = edges(rgb)
            exact = int((generated & guide).sum())
            matched_generated = int(
                (generated & cv2.dilate(guide.astype(np.uint8), kernel)).sum()
            )
            matched_guide = int(
                (guide & cv2.dilate(generated.astype(np.uint8), kernel)).sum()
            )
            generated_count, guide_count = int(generated.sum()), int(guide.sum())
            records.append(
                {
                    "frame": index,
                    "generated_edges": generated_count,
                    "guide_edges": guide_count,
                    "matched_generated_edges": matched_generated,
                    "matched_guide_edges": matched_guide,
                    "exact_intersection": exact,
                    **ratios(
                        matched_generated, matched_guide, generated_count, guide_count
                    ),
                }
            )
    generated, guide, matched_generated, matched_guide, exact = (
        sum(row[key] for row in records)
        for key in (
            "generated_edges",
            "guide_edges",
            "matched_generated_edges",
            "matched_guide_edges",
            "exact_intersection",
        )
    )
    return {
        "frame_count": len(records),
        "tolerance2_px": ratios(matched_generated, matched_guide, generated, guide),
        "exact": ratios(exact, exact, generated, guide),
        "per_frame": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.output)
    else:
        result = score(args.output / "generated.mp4", args.output / "guides")
        (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["tolerance2_px"]))


if __name__ == "__main__":
    main()
