"""Reproduce the 15-camera Vista4D CLIP proxy evaluation."""

import argparse
import csv
import io
import os
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
DATASET = "Eyeline-Labs/Vista4D-Eval-Data"
REVISION = "f084674c1acfc6b9316b1391b50472e76de32997"


def select_metadata(source, output):
    with urlopen(f"{source}/metadata.csv", timeout=60) as response:
        reader = csv.DictReader(io.TextIOWrapper(response, encoding="utf-8"))
        selected = {}
        for row in reader:
            selected.setdefault(row["video"], row)
            if len(selected) == 15:
                break
        fields = reader.fieldnames

    with (output / "metadata.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for seed, row in enumerate(selected.values(), start=42):
            writer.writerow({**row, "seed": seed})
    return set(selected)


def download_inputs(source, output, videos):
    with (
        urlopen(f"{source}/eval_data.tar", timeout=60) as response,
        tarfile.open(fileobj=response, mode="r|") as archive,
    ):
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if (
                len(parts) >= 2
                and parts[0] in {"recon_and_seg", "cameras"}
                and parts[1] in videos
                and (member.isfile() or member.isdir())
            ):
                archive.extract(member, output, filter="data")


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/vista4d/camera")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    data = output / "dataset"
    data.mkdir(parents=True, exist_ok=True)
    hub = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    source = f"{hub}/datasets/{DATASET}/resolve/{REVISION}"
    videos = select_metadata(source, data)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "tianyi/models/vista4d/run.sh"
    scorer = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-vista4d",
        "python",
        "-m",
        "evaluation.vista4d_camera.score",
    ]
    if ascend:
        runner = ROOT / "tianyi/platforms/Ascend_910B/vista4d/run.sh"
        env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/tianyi/vista4d/deps:/opt/tianyi/wam"
        scorer = [
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.vista4d_camera.score_ascend910b",
        ]

    if not args.score_only:
        download_inputs(source, data, videos)
        subprocess.run(
            [
                runner,
                "--metadata",
                "/outputs/dataset/metadata.csv",
                "--reconstruction-dir",
                "/outputs/dataset/recon_and_seg",
                "--camera-dir",
                "/outputs/dataset/cameras",
                "--output-dir",
                "/outputs",
            ],
            env=env,
            check=True,
        )
    subprocess.run(scorer, env=env, check=True)


if __name__ == "__main__":
    main()
