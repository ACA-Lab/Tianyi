"""Measure exact translation and rotation tag accuracy on 21 LAMP prompts."""

import argparse
import json
from pathlib import Path

from tianyi.models.lamp_qwen25_vl.infer import generate, load_model, parse_tags

FIXTURES = Path(__file__).with_name("fixtures.json")


def match_segment(tags, translation, rotations):
    for token, direction in zip(tags[:3], translation, strict=True):
        matches = token == direction
        if direction != "no":
            matches |= token.startswith((f"{direction}-", f"{direction}_"))
        if not matches:
            return False
    try:
        return [float(token) for token in tags[3:]] == rotations
    except ValueError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/lamp_motion21")
    )
    output = parser.parse_args().output_dir
    evaluate(output, load_model(), generate)


def evaluate(output, model, generate):
    output.mkdir(parents=True, exist_ok=True)
    fixtures = json.loads(FIXTURES.read_text())["samples"]
    samples = []
    for row in fixtures:
        response = generate(model, row["prompt"], row["seed"])
        tags = parse_tags(response)
        index = row["sample_index"]
        (output / f"{index:03d}_response.txt").write_text(response + "\n")
        (output / f"{index:03d}_tags.txt").write_text(" ".join(tags) + "\n")
        correct = len(tags) == row["expected_segments"] * 6 and all(
            match_segment(
                tags[start : start + 6],
                row["expected_translation"],
                row["expected_rotations"],
            )
            for start in range(0, len(tags), 6)
        )
        samples.append({"sample_index": index, "seed": row["seed"], "correct": correct})
    metrics = {
        "metric": "LAMP Motion21 exact tag accuracy",
        "value": sum(row["correct"] for row in samples) / len(samples),
        "samples": samples,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
