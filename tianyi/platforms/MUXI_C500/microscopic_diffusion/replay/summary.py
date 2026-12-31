"""Validate a full replay and report the GenEval mean over the two categories."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def main(out):
    fixture = rows(HERE / "geneval.jsonl")
    trace = rows(out / "trace.jsonl")
    outputs = json.loads((out / "outputs.json").read_bytes())
    scores = rows(out / "geneval_results.jsonl")
    verify(
        len(fixture) == len(scores) == len(outputs) == len(trace) == 100,
        "Expected exactly 100 requests, traces, images and scores",
    )
    verify(trace == rows(HERE / "control-trace.jsonl"), "Generation trace changed")
    verify(
        rows(out / "requests.jsonl") == rows(HERE / "requests.jsonl"), "Input changed"
    )
    verify(len(list((out / "images").rglob("*.png"))) == 100, "Image count changed")
    by_path = {row["filename"]: row for row in scores}
    hits = {"single_object": 0, "two_object": 0}
    for i, (meta, call, item) in enumerate(zip(fixture, trace, outputs)):
        path = f"/outputs/images/{i:05d}/samples/00000.png"
        score = by_path[path]
        image = out / Path(path).relative_to("/outputs")
        tag = "single_object" if i < 80 else "two_object"
        verify(
            item["position"] == i
            and item["seed"] == call["seed"] == 42 + i
            and item["path"] == path
            and item["sha256"] == hashlib.sha256(image.read_bytes()).hexdigest(),
            f"Output mismatch at position {i}",
        )
        verify(
            call["prompt"] == "Microscopic " + meta["prompt"]
            and score["prompt"] == meta["prompt"]
            and json.loads(score["metadata"]) == meta
            and score["tag"] == meta["tag"] == tag
            and type(score["correct"]) is bool,
            f"Detector input mismatch at position {i}",
        )
        hits[tag] += int(score["correct"])
    accuracy = {
        "single_object": hits["single_object"] / 80,
        "two_object": hits["two_object"] / 20,
    }
    return {
        "geneval_records": len(scores),
        "accuracy_by_category": accuracy,
        "geneval_overall": sum(accuracy.values()) / len(accuracy),
    }


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
