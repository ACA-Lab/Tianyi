"""Score the 15 same-pose clips on VBench's ten custom-input dimensions."""

import argparse
import json
import math
import os
import statistics
from pathlib import Path

from evaluation.vbench_i2v._score import decode_all_frames
from evaluation.vbench_t2v._score import framewise_background, judges

DIMENSIONS = (
    "subject_consistency",
    "background_consistency",
    "aesthetic_quality",
    "imaging_quality",
    "temporal_style",
    "overall_consistency",
    "human_action",
    "temporal_flickering",
    "motion_smoothness",
    "dynamic_degree",
)
METRIC = "supplementary_pose15_custom_vbench_macro_mean_10_same_pose"


def normalized_scores(dimension, entries, fixture_ids):
    scores = {}
    for row in entries:
        key = Path(row["video_path"]).stem
        value = float(row["video_results"])
        # MUSIQ returns raw 0–100 for each clip, even though its aggregate is 0–1.
        scores[key] = value / 100.0 if dimension == "imaging_quality" else value
    if (
        scores.keys() != fixture_ids
        or len(entries) != len(fixture_ids)
        or not all(math.isfinite(v) for v in scores.values())
    ):
        raise ValueError(f"Incomplete custom VBench scores for {dimension}")
    return scores


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framewise-background", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    output = Path("/outputs")
    videos = output / "videos"
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    prompts = {}
    ids = {row["fixture_id"] for row in fixtures}
    for row in fixtures:
        video = videos / (row["fixture_id"] + ".mp4")
        if decode_all_frames(video) != 49:
            raise ValueError(f"Expected 49 decoded frames in {video.name}")
        prompts[str(video)] = row["prompt"]

    work = output / "vbench"
    work.mkdir(exist_ok=True)
    os.chdir(work)
    judges(work, standard_annotations=False)
    import vbench
    from vbench import VBench

    if args.framewise_background:
        framewise_background()
    info = Path(vbench.__file__).with_name("VBench_full_info.json")
    judge = VBench(torch.device(args.device), str(info), str(work))
    per_video = {}
    means = {}
    for dimension in DIMENSIONS:
        judge.evaluate(
            str(videos),
            name=dimension,
            dimension_list=[dimension],
            prompt_list=prompts,
            local=True,
            mode="custom_input",
        )
        raw = json.loads((work / f"{dimension}_eval_results.json").read_text())
        scores = normalized_scores(dimension, raw[dimension][1], ids)
        per_video[dimension] = scores
        means[dimension] = statistics.fmean(scores.values())

    metrics = {
        METRIC: statistics.fmean(means.values()),
        "dimension_means": means,
        "per_video": per_video,
        "videos": len(fixtures),
        "pose_clips": 1,
    }
    (output / "vbench_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
