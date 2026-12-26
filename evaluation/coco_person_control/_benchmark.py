"""Prepare conditions, build requests or score the generated images."""

import argparse
import json
from pathlib import Path

from evaluation.coco_person_control.score import measure, prepare_cases
from evaluation.coco_person_rgbd.data import captions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "requests", "score"])
    parser.add_argument("model")
    parser.add_argument("--ascend", action="store_true")
    args = parser.parse_args()
    output = Path("/outputs")
    assets = output / "conditions" if args.ascend else Path("/assets")
    requests = output / "requests.jsonl"
    config = json.loads(Path("tianyi/models", args.model, "config.json").read_text())
    kind = config.get("condition", "canny")
    if args.stage == "prepare":
        prepare_cases(output, config, kind)
    elif args.stage == "requests":
        with requests.open("w") as stream:
            for index, row in enumerate(captions()):
                name = f"{index:03d}_{row['image_id']:012d}.png"
                request = {
                    "image_id": row["image_id"],
                    "caption": row["caption"],
                    "image": str(assets / name),
                    "prompt": row["caption"],
                    "seed": 42 + index,
                    "output": f"/outputs/images/{name}",
                }
                if kind == "canny":
                    request["condition"] = request["image"]
                stream.write(json.dumps(request) + "\n")
    else:
        cases = [json.loads(line) for line in requests.read_text().splitlines()]
        device = "cuda"
        if args.ascend and kind == "canny":
            device = "cpu"
        elif args.ascend:
            from tianyi.platforms.Ascend_910B.device import use_fp32

            use_fp32()
            device = "npu:0"
        result = measure(
            cases,
            output,
            score_edges=kind == "canny",
            device=device,
        )
        (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
