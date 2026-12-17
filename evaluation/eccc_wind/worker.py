"""Run one shard of the ECCC wind evaluation with one forecast pair on disk."""

import argparse
import csv
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import xarray as xr
from huggingface_hub import hf_hub_download

from evaluation.eccc_wind.evaluate import COUNT
from evaluation.eccc_wind.score import GRID_SHAPE, VARIABLES, score_grid
from tianyi.models.granite_wxc.infer import (
    REPO_ID,
    REVISION,
    input_dataset,
    load_pipeline,
    model_assets,
    predict,
)

DATA_URL = "https://hpfx.collab.science.gc.ca/~snow000/hrdps_domain"
DIRECTORIES = ("gdps_regridded", "hrdps")


def test_pairs():
    index = hf_hub_download(
        REPO_ID,
        "ECCC/indices/all_data/dataNoShuffleGdpsHdrpsTestVela.json",
        revision=REVISION,
    )
    official = json.loads(Path(index).read_text())
    with Path(__file__).with_name("files.csv").open(newline="") as manifest:
        files = list(csv.DictReader(manifest))
    return [(official[str(i)], files[2 * i : 2 * i + 2]) for i in range(COUNT)]


def fetch_file(directory, role, path, metadata):
    destination = directory / role / Path(path).name
    destination.parent.mkdir(exist_ok=True)
    with urlopen(f"{DATA_URL}/{role}/{destination.name}", timeout=90) as source:
        if source.headers["ETag"] != metadata["etag"]:
            raise ValueError(f"ECCC file has changed: {role}/{destination.name}")
        with destination.open("wb") as file:
            shutil.copyfileobj(source, file, length=8 << 20)
    if destination.stat().st_size != int(metadata["bytes"]):
        raise ValueError(f"Incomplete ECCC file: {role}/{destination.name}")
    return destination


def read_target(path):
    _, height, width = GRID_SHAPE
    with xr.open_dataset(path, decode_timedelta=False) as source:
        return np.concatenate(
            [source[name].isel(time=0).values[:, :height, :width] for name in VARIABLES]
        ).astype(np.float32)


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    pairs = test_pairs()
    scores = args.output_dir / "scores"
    predictions = args.output_dir / "predictions"
    scores.mkdir(parents=True, exist_ok=True)
    predictions.mkdir(exist_ok=True)
    if not args.score_only:
        assets = model_assets()
        model, config = load_pipeline(assets, device)
    for offset in range(args.count):
        index = args.start + offset * args.stride
        paths, metadata = pairs[index]
        with TemporaryDirectory(dir=args.output_dir) as scratch:
            directory = Path(scratch)
            destination = predictions / f"{index:03d}.npy"
            hrdps = fetch_file(directory, DIRECTORIES[1], paths[1], metadata[1])
            if args.score_only:
                prediction = np.load(destination)
                target = read_target(hrdps)
            else:
                gdps = fetch_file(directory, DIRECTORIES[0], paths[0], metadata[0])
                dataset = input_dataset(
                    assets, config, {index: (gdps, hrdps)}, directory
                )
                sample = dataset[index]
                prediction = predict(model, sample, 42 + index)
                target = sample["y"].float().numpy()
                np.save(destination, prediction, allow_pickle=False)
            metrics = score_grid(prediction, target)
            report = {
                "official_test_index": index,
                "seed": 42 + index,
                "metrics": metrics,
            }
            (scores / f"{index:03d}.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
            print(f"Scored ECCC test row {index}", flush=True)


if __name__ == "__main__":
    main()
