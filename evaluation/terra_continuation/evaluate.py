"""Score adjacent-frame RGB similarity for the 15 Terra continuation cases."""

import argparse
import json
from pathlib import Path

import numpy as np

from tianyi.models.terra.infer import (
    CONTEXT,
    HEIGHT,
    WIDTH,
    author_inputs,
    generate,
    load_frames,
    write_video,
)
from tianyi.models.video_frames import decode_frames, video_stream

METRIC = "terra_continuation_adjacent_rgb_similarity_15_proxy"
FRAMES = 7


def score(video):
    stream = video_stream(video)
    if (stream["width"], stream["height"]) != (WIDTH, HEIGHT):
        raise ValueError(f"Expected {WIDTH}×{HEIGHT} video: {video}")
    rgb = list(decode_frames(video, WIDTH, HEIGHT, "null"))
    if len(rgb) != FRAMES:
        raise ValueError(f"Expected {FRAMES} decoded frames: {video}")
    frames = np.asarray(rgb[CONTEXT:], dtype=np.int16)
    differences = np.abs(np.diff(frames, axis=0))
    return (1 - differences.mean(axis=(1, 2, 3)) / 255).tolist()


def main(*, device="cuda", generate_fn=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    videos = [args.work_dir / f"{row['case_id']}.mp4" for row in cases]
    if not args.score_only:
        starting_frames, template = author_inputs()
        images = load_frames(starting_frames, device)
        trajectories = json.loads(template.read_text())
        for case, video in zip(cases, videos):
            frames = generate_fn(
                images, trajectories, case["cmd"], case["seed"], FRAMES
            )
            write_video(video, frames)

    results = []
    for case, video in zip(cases, videos):
        pairs = score(video)
        results.append({**case, "pairs_3_to_6": pairs, "mean": sum(pairs) / len(pairs)})
    metrics = {
        "metric": METRIC,
        "precision_value": sum(row["mean"] for row in results) / len(results),
        "cases": results,
    }
    (args.work_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["precision_value"])


if __name__ == "__main__":
    main()
