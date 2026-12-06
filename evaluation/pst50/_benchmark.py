"""Bind each PST50 content image to its matching style reference and Judge roles."""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from evaluation.imgedit._benchmark import DATASET, MEMBERS, ROOT, judge_prompt

PST50 = {
    "repo_id": "zrgong/PST50",
    "repo_type": "dataset",
    "revision": "6ed86e34c37c558a0b2401d52f06603d619472e1",
}


def describe_roles(roles):
    return "; ".join(
        f"{index}. {name}: {description}"
        for index, (name, description) in enumerate(roles.items(), 1)
    )


def style_rubric(original, schema, roles):
    rubric = judge_prompt(original, schema)
    rubric["text"] = rubric["text"].replace(
        "an input image, a reference style, and the styled result.",
        f"named reference inputs in this order: {describe_roles(roles)}. The final image is the generated styled result.",
    )
    return rubric


def default_rubric(roles):
    archive = hf_hub_download(**DATASET, filename="Benchmark.tar")
    with tarfile.open(archive) as data:
        original = json.load(data.extractfile(f"{MEMBERS}/judge_prompt.json"))["style"]
    schema = json.loads((ROOT / "response_schema.json").read_text())
    return style_rubric(original, schema, roles)


def prepare(count, settings, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    edit_type = settings.get("edit_type", "style")
    rubric = settings.get("rubric") or default_rubric(settings["roles"])
    rubric["text"] = rubric["text"].replace(
        "<role_order_description>", describe_roles(settings["roles"])
    )
    (output / "rubrics.json").write_text(json.dumps({edit_type: rubric}))

    with (output / "requests.jsonl").open("w") as requests:
        for index in range(1, count + 1):
            sample_id = f"{settings['fixture_prefix']}{index:03d}"
            paths = []
            hashes = {}
            reference = (index - 1 + settings.get("reference_offset", 0)) % 50 + 1
            files = (f"content_709/in{index}.png", f"paired_style/tar{reference}.png")
            for role, filename in zip(settings["roles"], files, strict=True):
                path = inputs / Path(filename).name
                image = Path(hf_hub_download(**PST50, filename=filename)).read_bytes()
                path.write_bytes(image)
                paths.append(str(path))
                hashes[role] = hashlib.sha256(image).hexdigest()
            requests.write(
                json.dumps(
                    {
                        "sample_id": sample_id,
                        "edit_type": edit_type,
                        "prompt": settings["instruction"],
                        "image": paths,
                        "source_sha256": hashes,
                        "seed": 41 + index,
                        "output": str(output / "images" / f"{sample_id}.png"),
                    }
                )
                + "\n"
            )


if __name__ == "__main__":
    prepare(
        int(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path("/outputs")
    )
