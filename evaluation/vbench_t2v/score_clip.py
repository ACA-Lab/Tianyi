"""Run the official VBench custom-input judges on one generated clip."""

import argparse
import json
import math
import os
from pathlib import Path

from evaluation.vbench_i2v._score import decode_all_frames
from evaluation.vbench_t2v._custom_score import DIMENSIONS
from evaluation.vbench_t2v._score import framewise_background, judges


def score_clip(
    video, prompt, work, *, expected_frames, device, dimensions, framewise=False
):
    import torch

    decoded = decode_all_frames(video)
    if decoded != expected_frames:
        raise ValueError(f"Expected {expected_frames} decoded frames, got {decoded}")
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    judges(work, standard_annotations=False)
    import vbench
    from vbench import VBench

    if framewise:
        framewise_background()
    info = Path(vbench.__file__).with_name("VBench_full_info.json")
    evaluator = VBench(torch.device(device), str(info), str(work))
    scores = {}
    for dimension in dimensions:
        evaluator.evaluate(
            str(video),
            name=dimension,
            dimension_list=[dimension],
            prompt_list=[prompt],
            local=True,
            mode="custom_input",
        )
        result = json.loads((work / f"{dimension}_eval_results.json").read_text())
        score = float(result[dimension][0])
        if not math.isfinite(score):
            raise ValueError(f"Non-finite VBench score for {dimension}")
        scores[dimension] = score
    return {
        "videos": 1,
        "decoded_frames": decoded,
        f"macro_mean_{len(scores)}": sum(scores.values()) / len(scores),
        "dimensions": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--expected-frames", required=True, type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--exclude-dimension", action="append", choices=DIMENSIONS, default=[]
    )
    parser.add_argument("--framewise-background", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    metrics = score_clip(
        args.video.resolve(),
        args.prompt,
        output.parent / "vbench",
        expected_frames=args.expected_frames,
        device=args.device,
        dimensions=[name for name in DIMENSIONS if name not in args.exclude_dimension],
        framewise=args.framewise_background,
    )
    output.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
