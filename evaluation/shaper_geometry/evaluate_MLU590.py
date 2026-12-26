import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = "facebook/ShapeR-Evaluation"
REVISION = "9cfb6d65eae98bb4e8a61d38d573a8d0156b5c26"
SAMPLE = "BNB1045__lemon"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate ShapeR on the official lemon sample."
    )
    parser.add_argument("--model", choices=["shaper"], required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/shaper"))
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if not args.worker:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            ROOT / "scripts/run_mlu590.sh",
            "--shaper",
            "-m",
            "evaluation.shaper_geometry.evaluate_MLU590",
            "--model",
            args.model,
            "--worker",
            "--output-dir",
            "/outputs",
        ]
        if args.score_only:
            cmd.append("--score-only")
        subprocess.run(
            cmd,
            check=True,
            env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        )
        return

    from huggingface_hub import hf_hub_download

    from evaluation.shaper_geometry.score import score
    from tianyi.platforms.MLU_590.shaper.infer import reconstruct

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
    if not args.score_only:
        reconstruct(sample, args.output_dir, "balance")
    metrics = score(args.output_dir / f"{SAMPLE}.glb", sample)
    if not args.score_only:
        metrics["generation_seed"] = 613
    report = json.dumps(metrics, indent=2)
    (args.output_dir / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
