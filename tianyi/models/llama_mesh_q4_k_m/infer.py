"""Rank two continuations with the CUDA llama.cpp multiple-choice backend."""

import argparse
import json
import re
import struct
import subprocess
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download


def pack_string(text):
    encoded = text.encode()
    return struct.pack("<I", len(encoded)) + encoded


def write_tasks(rows, path):
    tasks = []
    for row in rows:
        labels = [int(choice == row.get("label")) for choice in range(2)]
        task = pack_string(f"Question: {row['goal']}\nAnswer:") + struct.pack("<I", 2)
        task += (
            pack_string(row["sol1"])
            + pack_string(row["sol2"])
            + struct.pack("<iiI", *labels, 0)
        )
        tasks.append(task)
    offset = 4 + 4 * len(tasks)
    offsets = []
    for task in tasks:
        offsets.append(offset)
        offset += len(task)
    path.write_bytes(
        struct.pack(f"<{len(tasks) + 1}I", len(tasks), *offsets) + b"".join(tasks)
    )


def rank(rows, *, executable="/opt/tianyi/llama-b4132/llama-perplexity"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "questions.bin"
        write_tasks(rows, data)
        result = subprocess.run(
            [
                executable,
                "-m",
                checkpoint,
                "-f",
                data,
                "--multiple-choice",
                *config["sampling"],
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )
    pattern = r"PIQA_CHOICE index=(\d+) predicted=(\d+) score0=(\S+) score1=(\S+)"
    choices = {}
    for position, choice, a, b in re.findall(pattern, result.stdout):
        choices[int(position)] = {
            "prediction": int(choice),
            "normalized_logprob": [float(a), float(b)],
        }
    return [choices[i] for i in range(len(rows))]


def main(rank=rank, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--question", required=True)
    parser.add_argument("--solutions", required=True, nargs=2)
    args = parser.parse_args()
    print(
        json.dumps(
            rank(
                [
                    {
                        "goal": args.question,
                        "sol1": args.solutions[0],
                        "sol2": args.solutions[1],
                    }
                ]
            )[0]
        )
    )


if __name__ == "__main__":
    main()
