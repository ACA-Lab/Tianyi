"""Run the 20 frozen ReCo-Bench edits and score their CLIP alignment."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("fixtures.json")


def prepare(output):
    from huggingface_hub import snapshot_download

    from evaluation.zip_members import file_hash

    rows = json.loads(FIXTURES.read_text())
    sources = {row["source_video"]: row["source_sha256"] for row in rows}
    data = Path(
        snapshot_download(
            "HiDream-ai/ReCo-Bench",
            repo_type="dataset",
            revision="e651511cd5ae39a493822755331613c77135c6a5",
            allow_patterns=list(sources),
        )
    )
    for name, expected in sources.items():
        if file_hash(data / name) != expected:
            raise ValueError(
                f"ReCo-Bench source differs from the evaluated file: {name}"
            )
    requests = [
        dict(
            source=str(data / row["source_video"]),
            prompt=row["prompt"],
            seed=row["seed"],
            output=str(output / "videos" / f"{row['case_position']:03d}.mp4"),
        )
        for row in rows
    ]
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(request, ensure_ascii=False) + "\n" for request in requests)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/sama_reco_bench"
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        prepare(output)
        return

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    for command in (
        [
            launcher,
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            "evaluation.sama_reco_bench.evaluate",
            "--prepare-only",
            "--output-dir",
            "/outputs",
        ],
        [
            ROOT / "tianyi/models/sama_14b/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        [
            launcher,
            "a100-cu124-sama-score",
            "python",
            "-m",
            "evaluation.sama_reco_bench.score",
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
