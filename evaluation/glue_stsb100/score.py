import argparse
import hashlib
import json
import random
from importlib import import_module
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from scipy.stats import pearsonr, spearmanr

URL = "https://dl.fbaipublicfiles.com/glue/data/STS-B.zip"
DEV_SHA256 = "fe7dc0632a5033562f3cadff991f6e8d9b9b6311861660e78c3c82eb7db67f59"


def select_pairs(dev):
    if hashlib.sha256(dev).hexdigest() != DEV_SHA256:
        raise ValueError("STS-B dev.tsv differs from the archived split")
    header, *lines = dev.decode().splitlines()
    # Sentences contain literal quotes; split the original TSV without CSV quote handling.
    keys = header.split("\t")
    pairs = [dict(zip(keys, line.split("\t"))) for line in lines]
    rng = random.Random(20261118)
    selected = []
    for source in ("images", "track5.en-en"):
        selected.extend(
            rng.sample([pair for pair in pairs if pair["filename"] == source], 50)
        )
    return sorted(selected, key=lambda pair: int(pair["index"]))


def score(predictions):
    gold = [row["gold_score"] for row in predictions]
    predicted = [row["cosine_similarity"] for row in predictions]
    pearson = float(pearsonr(gold, predicted).statistic)
    spearman = float(spearmanr(gold, predicted).statistic)
    return {
        "pearson_r": pearson,
        "spearman_r": spearman,
        "glue_task_mean_r": (pearson + spearman) / 2,
    }


def main():
    parser = argparse.ArgumentParser(description="Score the STS-B 100-pair subset")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with urlopen(URL) as response, ZipFile(BytesIO(response.read())) as archive:
        pairs = select_pairs(archive.read("STS-B/dev.tsv"))
    encode = import_module(f"tianyi.models.{args.model}.infer").load_encoder(
        args.device
    )
    predictions = []
    for pair in pairs:
        a, b = encode([pair["sentence1"], pair["sentence2"]])
        cosine = (a * b).sum().item()
        predictions.append(
            {
                "id": int(pair["index"]),
                "gold_score": float(pair["score"]),
                "cosine_similarity": cosine,
            }
        )
    result = json.dumps(
        {"sample_count": len(predictions), "metrics": score(predictions)},
        indent=2,
        allow_nan=False,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in predictions)
    )
    (args.output_dir / "metrics.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
