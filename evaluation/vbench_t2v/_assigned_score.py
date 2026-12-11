"""Score assigned VBench dimensions, then score five dimensions on every clip."""

import argparse
import json
import os
import random
from importlib import import_module
from pathlib import Path

from evaluation.vbench_i2v._score import decode_all_frames
from evaluation.vbench_t2v._score import judges

SUPPLEMENTAL = (
    "background_consistency",
    "aesthetic_quality",
    "imaging_quality",
    "motion_smoothness",
    "dynamic_degree",
)


def score_group(rows, dimensions, destination, device):
    import numpy as np
    import torch
    from vbench.utils import init_submodules, save_json

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    destination.mkdir(exist_ok=True)
    info = destination / "annotations.json"
    info.write_text(json.dumps(rows, indent=2) + "\n")
    modules = init_submodules(dimensions, local=True, read_frame=False)
    scores = {}
    counts = {}
    for dimension in dimensions:
        compute = getattr(import_module(f"vbench.{dimension}"), f"compute_{dimension}")
        score, records = compute(str(info), device, modules[dimension])
        save_json(
            {dimension: [score, records]}, str(destination / f"{dimension}_raw.json")
        )
        scores[dimension] = float(score)
        counts[dimension] = len(records)
    return scores, counts


def main(*, configure=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-name", required=True)
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--assigned-dimensions", nargs=15, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    output = Path("/outputs")
    work = output / "vbench"
    work.mkdir(exist_ok=True)
    os.chdir(work)
    judges(work)
    if configure:
        configure()

    import torch
    import vbench

    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    official = json.loads(
        Path(vbench.__file__).with_name("VBench_full_info.json").read_text()
    )
    rows = []
    for fixture, dimension in zip(fixtures, args.assigned_dimensions, strict=True):
        annotation = official[fixture["source_index"]]
        if (
            annotation["prompt_en"] != fixture["prompt"]
            or dimension not in annotation["dimension"]
        ):
            raise ValueError(
                f"Unexpected VBench annotation for {fixture['fixture_id']}"
            )
        video = output / "videos" / (fixture["fixture_id"] + ".mp4")
        if decode_all_frames(video) != args.expected_frames:
            raise ValueError(f"Unexpected frame count for {video.name}")
        row = {
            "prompt_en": fixture["prompt"],
            "dimension": [dimension],
            "video_list": [str(video)],
        }
        if "auxiliary_info" in annotation:
            row["auxiliary_info"] = annotation["auxiliary_info"]
        rows.append(row)
    dimensions = list(dict.fromkeys(args.assigned_dimensions))
    scores, counts = score_group(rows, dimensions, work / "assigned", device)
    for row in rows:
        row["dimension"].extend(SUPPLEMENTAL)
    extra_scores, extra_counts = score_group(
        rows, list(SUPPLEMENTAL), work / "supplemental", device
    )
    scores.update(extra_scores)
    metrics = {
        **{f"vbench_{key}": value for key, value in scores.items()},
        args.metric_name: sum(scores.values()) / len(scores),
        "decodable_rate": 1.0,
        "videos": len(fixtures),
        "dimension_sample_counts": {**counts, **extra_counts},
    }
    (output / "vbench_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
