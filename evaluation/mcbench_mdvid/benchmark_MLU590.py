"""Generate and score the fixed MC-Bench cases with MotionPro."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from cotracker.predictor import CoTrackerPredictor
from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.mcbench_mdvid.evaluate import (
    CASES,
    INPUTS,
    prepare_inputs,
    read_frames,
    track_queries,
)
from tianyi.models.motionpro.infer import PANEL_NAME, REPO, REVISION
from tianyi.platforms.MLU_590.motionpro.infer import (
    encode_clip,
    generate,
    load_model,
    seed_motion,
)


@torch.inference_mode()
def score_video(tracker, video, source):
    tracks = json.loads((source / "meta_data_new.json").read_text())["traj_key_points"]
    queries, targets = track_queries(tracks)
    with Image.open(source / "first_frame.png") as image:
        frames = read_frames(video, image.width)
    predictions, _ = tracker(frames, queries=queries[None])
    centers = predictions[0, 1:, 36::64].transpose(0, 1)
    distances = [
        (target - point).float().norm()
        for target, point in zip(
            targets.flatten(0, 1), centers.flatten(0, 1), strict=True
        )
    ]
    return float(sum(distances) / len(distances))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    output = parser.parse_args().output_dir
    cases = json.loads(CASES.read_text())
    inputs = output / "inputs"
    predictions = output / "predictions"
    prepare_inputs(inputs, cases)

    model = load_model(cases[0]["seed"])
    for position, case in enumerate(cases):
        relative = Path(case["category"], case["sample_id"])
        source = inputs / relative
        target = predictions / relative
        target.mkdir(parents=True, exist_ok=True)
        generate(
            model,
            source / INPUTS[0],
            source / INPUTS[1],
            source / INPUTS[2],
            target,
            case["seed"],
        )
        if position == 0:
            encode_clip(target / "pngs", target / PANEL_NAME)
    del model

    checkpoint = hf_hub_download(
        REPO, "tools/co-tracker/checkpoints/scaled_offline.pth", revision=REVISION
    )
    seed_motion(2025)
    tracker = CoTrackerPredictor(checkpoint=checkpoint).eval()
    results = []
    for case in cases:
        relative = Path(case["category"], case["sample_id"])
        score = score_video(
            tracker, predictions / relative / PANEL_NAME, inputs / relative
        )
        results.append({**case, "md_vid_distance_pixels": score})
    overall = mean(row["md_vid_distance_pixels"] for row in results)
    metrics = {"md_vid_distance_pixels": overall, "cases": results}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(overall)


if __name__ == "__main__":
    main()
