import argparse
import csv
import json
from pathlib import Path

import torch

from evaluation.verse19_merlin.prepare import prepare
from evaluation.verse19_merlin.score import summarize
from tianyi.models.merlin.infer import (
    centered_crop,
    encode_prompts,
    load_model,
    preprocessing,
    similarities,
)

VERTEBRAE = {
    **{f"T{i}": 7 + i for i in range(1, 13)},
    **{f"L{i}": 19 + i for i in range(1, 7)},
    "T13": 28,
}
POSITIVE = [
    "ct demonstrates vertebral compression fracture",
    "a fracture of the vertebral body is present",
    "there is a thoracolumbar spine fracture",
    "vertebral fractures are seen",
]
NEGATIVE = [
    "ct demonstrates no vertebral compression fracture",
    "the vertebral bodies are intact without fracture",
    "no fracture of the thoracolumbar spine is present",
    "there are no vertebral fractures",
]


def evaluate(data, labels, subjects, device="cuda:0"):
    prompts = POSITIVE + NEGATIVE
    model = load_model(device)
    text_features = encode_prompts(model, prompts)
    transform = preprocessing(include_mask=True)
    results = []
    for subject in subjects:
        volume = transform(
            {
                "image": str(data / "rawdata" / subject / f"{subject}_ct.nii.gz"),
                "mask": str(
                    data / "derivatives" / subject / f"{subject}_seg-vert_msk.nii.gz"
                ),
            }
        )
        image, mask = volume["image"], volume["mask"][0].long()
        grades = labels[subject.removeprefix("sub-verse").zfill(3)]
        for name, label_id in VERTEBRAE.items():
            if grades[name] in ("", "-1"):
                continue
            voxels = torch.nonzero(mask == label_id)
            if not voxels.numel():
                continue

            center = voxels.float().mean(0).round().long().tolist()
            scores = similarities(model, centered_crop(image, center), text_features)
            positive = sum(scores[: len(POSITIVE)]) / len(POSITIVE)
            negative = sum(scores[len(POSITIVE) :]) / len(NEGATIVE)
            prediction = int(positive > negative)
            results.append(
                {
                    "subject": subject,
                    "vertebra": name,
                    "center": center,
                    "target": int(int(grades[name]) > 0),
                    "prediction": prediction,
                    "cosine_similarities": dict(zip(prompts, scores)),
                }
            )
    return results


def main(device="cuda:0"):
    parser = argparse.ArgumentParser(
        description="Evaluate Merlin on the frozen VerSe19 fracture subset."
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()

    data, labels_path, subjects = prepare(args.work_dir)
    with labels_path.open(encoding="utf-8", newline="") as source:
        labels = {
            row["ID"].zfill(3): row for row in csv.DictReader(source, delimiter=";")
        }
    rows = evaluate(data, labels, subjects, device)
    if len(rows) != 319 or {row["subject"] for row in rows} != set(subjects):
        raise ValueError(
            "Expected 319 scorable vertebrae across the 34 frozen subjects"
        )
    (args.work_dir / "predictions.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    metrics = json.dumps(summarize(rows), indent=2)
    (args.work_dir / "metrics.json").write_text(metrics + "\n", encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
