"""Prepare the fixed 50 single-turn ImgEdit requests and their Judge rubrics."""

import hashlib
import json
import re
import sys
import tarfile
from pathlib import Path

DATASET = {
    "repo_id": "sysuyy/ImgEdit",
    "repo_type": "dataset",
    "revision": "f8de753484a2b6bd37f135fd20d308b66b09a523",
}
ROOT = Path(__file__).resolve().parent
MEMBERS = "Benchmark/singleturn"
LABELS = re.compile(r"^\s*([^:\n]+):\s*A number from 1 to 5\.", re.MULTILINE)


def judge_prompt(original, schema):
    example, instruction = original.split("editing instruction is", 1)
    labels = [
        value.strip()
        for value in LABELS.findall(example.split("Example Response Format:")[1])
    ]
    d0, d1, d2 = labels
    substitutions = {"d0": d0, "d1": d1, "d2": d2}
    return {
        "labels": labels,
        "text": example
        + schema["before_instruction"].format(**substitutions)
        + "editing instruction is"
        + instruction
        + schema["last"].format(**substitutions),
    }


def prepare(archive, output, ids, instructions=None):
    schema = json.loads((ROOT / "response_schema.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    (output / "inputs").mkdir(exist_ok=True)
    with tarfile.open(archive) as data:
        annotations = json.load(data.extractfile(f"{MEMBERS}/singleturn.json"))
        rubrics = json.load(data.extractfile(f"{MEMBERS}/judge_prompt.json"))
        (output / "rubrics.json").write_text(
            json.dumps(
                {key: judge_prompt(value, schema) for key, value in rubrics.items()}
            )
        )
        with (output / "requests.jsonl").open("w") as requests:
            for index, sample_id in enumerate(ids):
                row = annotations[str(sample_id)]
                image = data.extractfile(f"{MEMBERS}/{row['id']}").read()
                (output / "inputs" / f"{sample_id}.jpg").write_bytes(image)
                task = (
                    row
                    if instructions is None
                    else instructions.get(str(sample_id), instructions)
                )
                request = {
                    "sample_id": str(sample_id),
                    "edit_type": task["edit_type"],
                    "prompt": task["prompt"],
                    "image": f"/outputs/inputs/{sample_id}.jpg",
                    "seed": 42 + index,
                    "source_sha256": hashlib.sha256(image).hexdigest(),
                    "output": f"/outputs/images/{sample_id}.png",
                }
                requests.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    from huggingface_hub import hf_hub_download

    archive = hf_hub_download(**DATASET, filename="Benchmark.tar")
    ids = json.loads((ROOT / "samples.json").read_text())
    instructions = (
        json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) > 2 else None
    )
    prepare(archive, Path("/outputs"), ids[: int(sys.argv[1])], instructions)
