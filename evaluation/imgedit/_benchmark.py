"""Prepare the fixed 50 single-turn ImgEdit requests and their Judge rubrics."""

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path

DATASET = {
    "repo_id": "sysuyy/ImgEdit",
    "repo_type": "dataset",
    "revision": "f8de753484a2b6bd37f135fd20d308b66b09a523",
}
ROOT = Path(__file__).resolve().parent
MEMBERS = "Benchmark/singleturn"
EXCLUSIONS = {"flux1_kontext_dev": (1020, 1026, 433)}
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


def prepare(
    archive,
    output,
    ids,
    instructions=None,
    source_descriptions=None,
    *,
    exclude=(),
    v2_2=False,
):
    schema = json.loads((ROOT / "response_schema.json").read_text())
    if v2_2:
        schema["last"] = ""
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
                if sample_id in exclude:
                    continue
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
                if source_descriptions is not None:
                    description = source_descriptions[str(sample_id)]
                    if description["source_sha256"] != request["source_sha256"]:
                        raise ValueError(
                            f"Source description does not match image {sample_id}"
                        )
                    request["source_description"] = description["source_description"]
                requests.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", type=int)
    parser.add_argument("instructions", type=Path, nargs="?")
    parser.add_argument("--source-descriptions", type=Path)
    parser.add_argument("--v2-2", action="store_true")
    parser.add_argument("--exclude", nargs="+", type=int, default=())
    args = parser.parse_args()
    archive = hf_hub_download(**DATASET, filename="Benchmark.tar")
    ids = json.loads((ROOT / "samples.json").read_text())
    instructions = (
        json.loads(args.instructions.read_text()) if args.instructions else None
    )
    descriptions = (
        json.loads(args.source_descriptions.read_text())
        if args.source_descriptions
        else None
    )
    prepare(
        archive,
        Path("/outputs"),
        ids[: args.count],
        instructions,
        descriptions,
        exclude=args.exclude,
        v2_2=args.v2_2,
    )
