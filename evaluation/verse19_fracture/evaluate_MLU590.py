"""Evaluate Merlin on the VerSe19 test scans with graded vertebrae."""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tianyi.platforms.MLU_590.merlin.vertebrae import VERTEBRAE  # noqa: E402

TEST_URL = "https://s3.bonescreen.de/public/VerSe-complete/dataset-verse19test.zip"
LABELS_URL = "https://osf.io/download/zy68u/"
TEST_SHA = "c015dddc96865ec1d2fed02975c1f1146f5de9264e2dbbb95f309d56977d39cd"
LABELS_SHA = "9859a382c65bb23c374db7e269a7e090a928e0f6ea3fe1510f42407e186b5629"


def fetch(url, path, expected):
    with TemporaryDirectory(dir=path.parent) as staging:
        if not path.exists():
            candidate = Path(staging) / path.name
            with urlopen(url, timeout=90) as response, candidate.open("wb") as file:
                shutil.copyfileobj(response, file)
        else:
            candidate = path
        digest = sha256()
        with candidate.open("rb") as file:
            for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {candidate.name}")
        if candidate != path:
            candidate.replace(path)


def prepare(output):
    archive_path = output / "dataset-verse19test.zip"
    labels_path = output / "Genant_Fractures_thoracolumbar_reference.csv"
    fetch(TEST_URL, archive_path, TEST_SHA)
    fetch(LABELS_URL, labels_path, LABELS_SHA)
    with labels_path.open(newline="") as file:
        labels = {
            row["ID"].zfill(3): {
                name: int(row[name])
                for name in VERTEBRAE
                if row[name] not in ("", "-1")
            }
            for row in csv.DictReader(file, delimiter=";")
        }

    cases, reference = [], {}
    data = output / "inputs"
    data.mkdir(exist_ok=True)
    with ZipFile(archive_path) as archive:
        members = {PurePosixPath(path).name: path for path in archive.namelist()}
        for filename in sorted(members):
            match = re.fullmatch(r"(sub-verse(\d+))_ct\.nii\.gz", filename)
            if match is None:
                continue
            subject, identifier = match.groups()
            grades = labels.get(identifier.zfill(3))
            if not grades:
                continue
            mask = f"{subject}_seg-vert_msk.nii.gz"
            for entry in (filename, mask):
                with (
                    archive.open(members[entry]) as source,
                    (data / entry).open("wb") as target,
                ):
                    shutil.copyfileobj(source, target)
            cases.append(
                {
                    "subject_id": subject,
                    "image": f"/outputs/inputs/{filename}",
                    "mask": f"/outputs/inputs/{mask}",
                    "vertebrae": list(grades),
                }
            )
            reference[subject] = grades
    if len(cases) != 34 or sum(map(len, reference.values())) != 319:
        raise ValueError("Expected 319 grades across 34 VerSe19 test subjects")
    (output / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    return reference


def score(output, reference):
    predictions = json.loads((output / "predictions.json").read_text())
    expected = {
        (subject, name) for subject, grades in reference.items() for name in grades
    }
    observed = {(row["subject_id"], row["vertebra"]) for row in predictions}
    if observed != expected or len(predictions) != len(expected):
        raise ValueError("Predictions must include exactly the 319 graded vertebrae")

    tp = fp = fn = 0
    for row in predictions:
        actual = reference[row["subject_id"]][row["vertebra"]] > 0
        predicted = row["prediction"] == 1
        tp += actual and predicted
        fp += not actual and predicted
        fn += actual and not predicted
    denominator = 2 * tp + fp + fn
    metrics = {
        "vertebra_f1": 2 * tp / denominator if denominator else 0.0,
        "vertebrae": len(predictions),
        "subjects": len(reference),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"VerSe19 vertebra F1 {metrics['vertebra_f1']:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["merlin"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (args.output_dir or ROOT / "outputs/merlin/verse19").resolve()
    output.mkdir(parents=True, exist_ok=True)
    reference = prepare(output)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--manifest",
            "/outputs/cases.json",
            "--output",
            "/outputs/predictions.json",
        ],
        check=True,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
    )
    score(output, reference)


if __name__ == "__main__":
    main()
