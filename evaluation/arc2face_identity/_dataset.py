"""Prepare the frozen 48 Commons reference portraits and seed assignments."""

import json
from pathlib import Path

from evaluation.commons_portraits.data import references

POSITIONS = Path(__file__).with_name("positions.json")


def main():
    output = Path("/outputs")
    inputs = output / "inputs"
    inputs.mkdir(exist_ok=True)
    positions = json.loads(POSITIONS.read_text())
    with (output / "requests.jsonl").open("w") as requests:
        for index, (_, image) in enumerate(references(positions=set(positions))):
            source = inputs / f"{index:03d}.png"
            image.save(source)
            row = {
                "image": str(source),
                "seed": 42 + index,
                "output": str(output / "generated" / source.name),
            }
            requests.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
