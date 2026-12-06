import argparse
import json
from pathlib import Path


def summarize(rows):
    tp = sum(row["target"] == 1 and row["prediction"] == 1 for row in rows)
    fp = sum(row["target"] == 0 and row["prediction"] == 1 for row in rows)
    fn = sum(row["target"] == 1 and row["prediction"] == 0 for row in rows)
    tn = len(rows) - tp - fp - fn
    total = 2 * tp + fp + fn
    return {
        "f1": 2 * tp / total if total else 0.0,
        "count": len(rows),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Score a completed VerSe19 Merlin evaluation."
    )
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.predictions.read_text(encoding="utf-8"))
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
