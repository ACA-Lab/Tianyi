import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from evaluation.shaper_geometry.score import score
from tianyi.models.shaper.infer import reconstruct

DATASET = "facebook/ShapeR-Evaluation"
REVISION = "9cfb6d65eae98bb4e8a61d38d573a8d0156b5c26"
SAMPLE = "BNB1045__lemon"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate ShapeR on the official lemon sample."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    sample = Path(
        hf_hub_download(
            DATASET, SAMPLE + ".pkl", repo_type="dataset", revision=REVISION
        )
    )
    if (
        hashlib.sha256(sample.read_bytes()).hexdigest()
        != "c5aac7d0dcfd5b4b75260fb0b41819fc6028796e713c7bb7c2493b68de20c4cd"
    ):
        raise ValueError("Unexpected ShapeR reference pickle")
    reconstruct(sample, args.output_dir, "balance")
    metrics = score(args.output_dir / f"{SAMPLE}.glb", sample)
    metrics["generation_seed"] = 613
    report = json.dumps(metrics, indent=2)
    (args.output_dir / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
