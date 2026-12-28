"""Score the 15 archived MC-Bench cases with the author's MD-Vid metric."""

import argparse
import json
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from cotracker.predictor import CoTrackerPredictor
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.interpolate import PchipInterpolator

from tianyi.models.motionpro.infer import (
    FRAMES,
    PANEL_NAME,
    REPO,
    REVISION,
    encode_clip,
    generate,
    load_model,
    set_seed,
)

INPUTS = (
    "first_frame.png",
    "first_frame_mask.png",
    "meta_data.json",
    "meta_data_new.json",
)
CASES = Path(__file__).with_name("cases.json")


def prepare_inputs(root, cases):
    archive = hf_hub_download(REPO, "data/MC-Bench.tar", revision=REVISION)
    with tarfile.open(archive, "r:") as bundle:
        for case in cases:
            relative = Path(case["category"], case["sample_id"])
            directory = root / relative
            directory.mkdir(parents=True, exist_ok=True)
            for name in INPUTS:
                member = bundle.extractfile(f"MC-Bench/{relative.as_posix()}/{name}")
                with member:
                    (directory / name).write_bytes(member.read())


def read_frames(path, width):
    video = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            available, frame = video.read()
            if not available:
                break
            frames.append(cv2.cvtColor(frame[:, -width:], cv2.COLOR_BGR2RGB))
    finally:
        video.release()
    if len(frames) != FRAMES:
        raise ValueError(f"{path}: expected {FRAMES} frames, got {len(frames)}")
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)[None].float()


def track_queries(tracks):
    queries, targets = [], []
    for track in tracks:
        points = np.asarray(track)
        if len(points) == 1:
            points = np.concatenate((points, points + 1))
        x, y = map(int, points[0])
        queries.extend(
            [0, i, j]
            for i in range(max(x - 4, 0), x + 4)
            for j in range(max(y - 4, 0), y + 4)
        )
        interpolate = PchipInterpolator(np.linspace(0, 1, len(points)), points)
        targets.append(interpolate(np.linspace(0, 1, FRAMES))[1:])
    return torch.tensor(queries).float(), torch.tensor(np.asarray(targets)).float()


@torch.inference_mode()
def score_video(tracker, path, source):
    tracks = json.loads((source / "meta_data_new.json").read_text())["traj_key_points"]
    queries, targets = track_queries(tracks)
    with Image.open(source / "first_frame.png") as image:
        frames = read_frames(path, image.width)
    device = next(tracker.parameters()).device
    predictions, _ = tracker(frames.to(device), queries=queries[None].to(device))
    centers = predictions[0, 1:, 36::64].cpu().transpose(0, 1)
    distances = [
        (target - point).norm()
        for target, point in zip(
            targets.flatten(0, 1), centers.flatten(0, 1), strict=True
        )
    ]
    return round((sum(distances) / len(distances)).item(), 5)


def export_augmentation(cases, inputs, output):
    output.mkdir(parents=True, exist_ok=True)
    for case in cases:
        relative = Path(case["category"], case["sample_id"])
        with Image.open(inputs / relative / INPUTS[0]) as image:
            width, height = image.size
        seed = case["seed"]
        set_seed(seed)
        image = torch.empty((1, 3, height, width), dtype=torch.float32, device="cuda")
        noise = torch.randn_like(image).cpu().numpy()
        np.save(output / f"{seed}.npy", noise)


def main(*, reuse_a100_augmentation=False, device="cuda:0", tracker_device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--skip-generation", action="store_true")
    if not reuse_a100_augmentation:
        action.add_argument("--export-augmentation", action="store_true")
    args = parser.parse_args()

    cases = json.loads(CASES.read_text())
    inputs = args.output_dir / "inputs"
    prepare_inputs(inputs, cases)
    augmentation = args.output_dir / "a100-augmentation"
    if not reuse_a100_augmentation and args.export_augmentation:
        export_augmentation(cases, inputs, augmentation)
        return

    if not args.skip_generation:
        if reuse_a100_augmentation and not augmentation.is_dir():
            parser.error(
                f"Export A100 augmentation into {augmentation} before generation"
            )
        # The archive initialized the generator twice, once for each run.
        model = load_model(cases[0]["seed"], device=device)
        for position, case in enumerate(cases):
            if position == 1:
                del model
                model = load_model(case["seed"], device=device)
            relative = Path(case["category"], case["sample_id"])
            source = inputs / relative
            output = args.output_dir / "predictions" / relative
            noise = (
                torch.from_numpy(np.load(augmentation / f"{case['seed']}.npy"))
                if reuse_a100_augmentation
                else None
            )
            generate(
                model,
                source / INPUTS[0],
                source / INPUTS[1],
                source / INPUTS[2],
                output,
                case["seed"],
                noise,
            )
            if position == 0:
                encode_clip(output / "pngs", output / PANEL_NAME)
        del model

    checkpoint = hf_hub_download(
        REPO, "tools/co-tracker/checkpoints/scaled_offline.pth", revision=REVISION
    )
    set_seed(2025)
    tracker = CoTrackerPredictor(checkpoint=checkpoint).eval().to(tracker_device)
    samples = []
    groups = defaultdict(list)
    for case in cases:
        relative = Path(case["category"], case["sample_id"])
        video = args.output_dir / "predictions" / relative / PANEL_NAME
        distance = score_video(tracker, video, inputs / relative)
        samples.append({**case, "md_vid_pixels": distance})
        groups[case["category"]].append(distance)

    result = {
        "md_vid_pixels": statistics.mean(row["md_vid_pixels"] for row in samples),
        "category_means": {
            name: statistics.mean(values) for name, values in groups.items()
        },
        "samples": samples,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
