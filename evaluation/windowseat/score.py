"""Score the official WindowSeat benchmarks and the weighted SIR2-500 result."""

import json
from pathlib import Path

from windowseat_reproducibility import compute_metrics, compute_sir2_500_weighted

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def prediction_stem(path):
    return path.stem.removesuffix("_windowseat_output")


def pairing(request):
    prediction = Path(request["output"])
    reference = Path(request["reference"])
    predicted = sorted(
        (p for p in prediction.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
        key=prediction_stem,
    )
    targets = sorted(
        p for p in reference.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
    )
    stems = [prediction_stem(path) for path in predicted]
    if request["name"].startswith("SIR2-500 "):
        stems = [stem.replace("-m-", "-g-").replace("_m", "_g") for stem in stems]
    if len(stems) != request["count"] or stems != [path.stem for path in targets]:
        raise ValueError(f"Prediction/reference pairing differs from {request['name']}")
    return [
        {"prediction": path.name, "ground_truth": target.name}
        for path, target in zip(predicted, targets, strict=True)
    ]


def score(output):
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    metrics, pairs = {}, {}
    for row in requests:
        name = row["name"]
        pairs[name] = pairing(row)
        metrics[name] = compute_metrics(row["output"], row["reference"], name)
    metrics["sir2_500_weighted"] = compute_sir2_500_weighted(metrics)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (output / "pairs.json").write_text(json.dumps(pairs, indent=2) + "\n")


if __name__ == "__main__":
    score(Path("/outputs"))
