"""Measure CHScore agreement with 15 frozen VBench motion preferences."""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
DATASET = "xju-arlab/vbench-repair"


def prepare_videos(output, fixture):
    hub = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    origin = f"{hub}/datasets/{DATASET}/resolve/{fixture['revision']}"
    videos = output / "videos"
    videos.mkdir(exist_ok=True)

    def download(item):
        name, source = item
        with urlopen(f"{origin}/{quote(source['path'])}", timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != source["sha256"]:
            raise ValueError(f"Video differs from the frozen VBench asset: {name}")
        (videos / name).write_bytes(data)

    with ThreadPoolExecutor(max_workers=5) as executor:
        list(executor.map(download, fixture["videos"].items()))


def agreement(pairs, scores):
    rows = []
    for pair in pairs:
        score_a = scores[f"/outputs/videos/{pair['a']}"]["TSI_score"]
        score_b = scores[f"/outputs/videos/{pair['b']}"]["TSI_score"]
        credit = (
            0.5
            if score_a == score_b
            else int((score_a > score_b) == pair["a_preferred"])
        )
        rows.append({**pair, "score_a": score_a, "score_b": score_b, "credit": credit})
    return {"mean_agreement": mean(row["credit"] for row in rows), "pairs": rows}


def main(*, runner="tianyi/models/chronomagic_chscore/run.sh", model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if model is not None:
        parser.add_argument("--model", choices=[model], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/chronomagic_chscore/vbench")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    if not args.score_only:
        prepare_videos(output, fixture)
        subprocess.run(
            [
                ROOT / runner,
                "--videos",
                *(f"/outputs/videos/{name}" for name in fixture["videos"]),
                "--output",
                "/outputs/scores.json",
            ],
            env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
            check=True,
        )

    scores = json.loads((output / "scores.json").read_text())
    result = agreement(fixture["pairs"], scores)
    (output / "agreement.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["mean_agreement"])


if __name__ == "__main__":
    main()
