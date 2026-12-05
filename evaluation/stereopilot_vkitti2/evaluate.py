"""Score 15 StereoPilot outputs against the paired Virtual KITTI 2 right view."""

import argparse
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import imageio.v3 as iio
import numpy as np
from skimage.metrics import structural_similarity

from evaluation.stereopilot_vkitti2._dataset import CLIPS, FRAMES, VARIATIONS, prepare

METRIC_URL = (
    "https://raw.githubusercontent.com/song2yu/Mono2Stereo/"
    "613d41329edfc20452c4085891ab8b4b0901a9b1/utils_depth/metrics.py"
)


def score_frame(metric, predicted, reference, left):
    rmse = float(np.sqrt(np.mean((predicted.astype(np.float32) - reference) ** 2)))
    return {
        "siou": float(metric.compute_siou(predicted, reference, left)),
        "identity_siou": float(metric.compute_siou(left, reference, left)),
        "rmse": rmse,
        "psnr_db": float(20 * np.log10(255 / rmse)) if rmse else float("inf"),
        "ssim": float(
            structural_similarity(predicted, reference, win_size=7, channel_axis=2)
        ),
    }


def mean(rows):
    return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}


def score(output, metric):
    requests = [
        json.loads(row) for row in (output / "requests.jsonl").read_text().splitlines()
    ]
    if len(requests) != CLIPS * len(VARIATIONS):
        raise ValueError(f"Expected 15 paired clips, found {len(requests)}")
    per_clip = {}
    for row in requests:
        video = Path(row["output"])
        clip = video.stem
        frames = list(iio.imiter(video))
        if len(frames) != FRAMES:
            raise ValueError(
                f"Expected {FRAMES} decoded frames in {video}, found {len(frames)}"
            )
        values = []
        for index, predicted in enumerate(frames):
            left = iio.imread(output / "camera_0" / clip / f"{index:03d}.png")
            reference = iio.imread(output / "camera_1" / clip / f"{index:03d}.png")
            values.append(score_frame(metric, predicted, reference, left))
        per_clip[clip] = mean(values)
    result = {"macro_mean": mean(list(per_clip.values())), "clips": per_clip}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["macro_mean"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.prepare_only:
        prepare(output)
        return
    with TemporaryDirectory(prefix="mono2stereo-") as directory:
        source = Path(directory) / "metrics.py"
        urlretrieve(METRIC_URL, source)
        spec = importlib.util.spec_from_file_location("mono2stereo_metrics", source)
        metric = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(metric)
        score(output, metric)


if __name__ == "__main__":
    main()
