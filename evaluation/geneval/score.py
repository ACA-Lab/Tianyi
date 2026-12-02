import argparse
import json
import subprocess
import sys
from pathlib import Path

import mmdet
import pandas as pd
from torch.hub import download_url_to_file, get_dir

GENEVAL = Path("/opt/geneval")
DETECTOR = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco"
DETECTOR_URL = (
    f"https://download.openmmlab.com/mmdetection/v2.0/mask2former/{DETECTOR}/"
    f"{DETECTOR}_20220504_001756-743b7d99.pth"
)


def main():
    parser = argparse.ArgumentParser(description="Score generated images with GenEval.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()

    prompts = (GENEVAL / "prompts/evaluation_metadata.jsonl").read_text().splitlines()
    if not 1 <= args.count <= len(prompts):
        parser.error(f"--count must be between 1 and {len(prompts)}")
    expected = [json.loads(row) for row in prompts[: args.count]]

    detector = Path(get_dir()) / "checkpoints" / f"{DETECTOR}.pth"
    if not detector.exists():
        detector.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(DETECTOR_URL, str(detector), hash_prefix="743b7d99")
    config = Path(mmdet.__file__).parent / ".mim/configs/mask2former" / f"{DETECTOR}.py"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = args.output_dir / "geneval_results.jsonl"
    subprocess.run(
        [
            sys.executable,
            GENEVAL / "evaluation/evaluate_images.py",
            args.images,
            "--outfile",
            results,
            "--model-config",
            config,
            "--model-path",
            detector.parent,
        ],
        check=True,
    )
    rows = pd.read_json(results, orient="records", lines=True)
    positions = rows["filename"].map(
        lambda filename: int(Path(filename).parents[1].name)
    )
    actual = rows.set_index(positions).sort_index()["metadata"].map(json.loads)
    if actual.index.tolist() != list(range(args.count)) or actual.tolist() != expected:
        raise ValueError("GenEval results do not cover the requested prompts once each")
    scores = rows.groupby("tag")["correct"].mean()
    metrics = {
        "geneval_records": len(rows),
        "geneval_overall": float(scores.mean()),
        "accuracy_by_category": scores.to_dict(),
    }
    (args.output_dir / "geneval_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    print(f"GenEval ({len(rows)} images): {scores.mean():.5f}")


if __name__ == "__main__":
    main()
